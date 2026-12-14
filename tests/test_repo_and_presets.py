"""CPU-safe verification suite for EvolveEngine-Spark packaging, presets, patchers, V3 exclusion, and CLI."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "evolveengine_spark"
RUNTIME_ROOT = PKG_ROOT / "runtime"
PATCHER_ROOT = PKG_ROOT / "patchers"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from evolveengine_spark import PRESETS, build_stage_a_engine_overlay, get_preset
from evolveengine_spark.cli import main as cli_main
from evolveengine_spark.patchers.ee_int4_full_patcher import apply_int4_full_kv_patch
from evolveengine_spark.patchers.ee_sparse_full_patcher import apply_sparse_full_kv_patch
from evolveengine_spark.probe_hooks import CLEAN_PROBE_PY


class TestRepoIntegrity(unittest.TestCase):
    def test_all_python_files_compile_cleanly(self) -> None:
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 19)
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))
            compile(src, str(path), "exec")

    def test_embedded_probe_source_compiles(self) -> None:
        compile(CLEAN_PROBE_PY, "<CLEAN_PROBE_PY>", "exec")

    def test_all_builder_copied_runtime_files_exist(self) -> None:
        builder_src = (PKG_ROOT / "builder.py").read_text(encoding="utf-8")
        referenced = sorted(set(re.findall(r'(?:HARNESS_DIR|RUNTIME_DIR)\s*/\s*"([^"]+\.py)"', builder_src)))
        self.assertGreaterEqual(len(referenced), 12)
        self.assertIn("ee_gb10_mixed_full_kv.py", referenced)
        for fname in referenced:
            self.assertTrue((RUNTIME_ROOT / fname).is_file(), f"Missing runtime module: {fname}")

    def test_no_hardcoded_lab_paths_or_private_ips(self) -> None:
        bad_pattern = re.compile(r"(/home/tier/|/data/models/|192\.168\.\d+\.\d+|spark-c3bc|spark-cabb)")
        scan_paths = (
            list(SRC_ROOT.rglob("*.py"))
            + list((REPO_ROOT / "benchmarks").rglob("*.py"))
            + list((REPO_ROOT / "configs").rglob("*.json"))
            + list((REPO_ROOT / "results").rglob("*.json"))
            + list((REPO_ROOT / "paper").rglob("*.py"))
            + list((REPO_ROOT / "paper").rglob("*.tex"))
            + list((REPO_ROOT / "tests").rglob("*.py"))
        )
        for path in scan_paths:
            if path.name == "test_repo_and_presets.py":
                continue
            txt = path.read_text(encoding="utf-8")
            self.assertIsNone(bad_pattern.search(txt), f"Unexpected private path/IP in {path}")

    def test_benchmarks_are_standalone_with_no_missing_imports(self) -> None:
        bdir = REPO_ROOT / "benchmarks"
        self.assertTrue(bdir.is_dir())
        allowed_3p = {"torch", "triton", "transformers", "numpy"}
        siblings = {p.stem for p in bdir.glob("*.py")}
        stdlib = sys.stdlib_module_names
        for p in sorted(bdir.glob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".")[0]
                        self.assertIn(top, stdlib | allowed_3p | siblings, f"Missing import {a.name} in {p.name}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(top, stdlib | allowed_3p | siblings, f"Missing import {node.module} in {p.name}:{node.lineno}")

    def test_reproducibility_docs_and_sanitized_results_valid(self) -> None:
        for rel in (
            "REPRODUCE.md",
            "CITATION.cff",
            "results/README.md",
            "paper/README.md",
            "paper/manuscript.pdf",
            "paper/manuscript.tex",
            "paper/references.bib",
            "paper/scripts/generate_figures.py",
        ):
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing {rel}")
        json_files = sorted((REPO_ROOT / "results").glob("*.json"))
        self.assertGreaterEqual(len(json_files), 21)
        for jf in json_files:
            data = json.loads(jf.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)

    def test_rejected_v3_aggressive_params_excluded(self) -> None:
        """Ensure rejected OPT-013 V3 params (EXTEND_V3 / SplitK_Q16 / max_work=288 / chunk 16384) are NOT in code/presets."""
        forbidden = re.compile(r"(EE_INT4_EXTEND_V3|_gb10_int4_splitk_q16|EE_INT4_MAX_WORK|max_work\s*=\s*288)")
        for path in list(SRC_ROOT.rglob("*.py")) + list((REPO_ROOT / "deploy").rglob("*.sh")) + [REPO_ROOT / "configs" / "presets.json"]:
            txt = path.read_text(encoding="utf-8")
            self.assertIsNone(forbidden.search(txt), f"Rejected OPT-013 V3 symbol found in {path}")

        for name, preset in PRESETS.items():
            self.assertEqual(
                preset.env.get("EE_IDLE_PREFILL_CHUNK_SIZE"),
                "8192",
                f"Preset {name} must keep certified EE_IDLE_PREFILL_CHUNK_SIZE=8192 (not 16384)",
            )

    def test_presets_match_builder_signature_and_preserve_b3_plus_b4(self) -> None:
        import inspect

        sig_params = set(inspect.signature(build_stage_a_engine_overlay).parameters) - {"dest"}
        self.assertIn("int4_full_sink_tokens", sig_params)
        self.assertIn("int4_full_recent_tokens", sig_params)

        expected_presets = {
            "sparse-cr64-cal-aggq-anchor-22k",
            "sparse-cr64-cal-aggq-anchor-16k",
            "sparse-cr64-anchor-22k",
            "sparse-cr64-mean-22k",
            "sparse-cr64-mean-16k",
            "b5-sparse-cr64-badak-256k",
            "b5-sparse-cr64-badak-office",
            "b4-mixed-int4-dynk",
            "b4-mixed-int4-k6-256k",
            "b3-fp8-lossless",
            "b3-int4-k6",
            "b3-int4-dynk",
            "b3-int4-k6-256k",
            "b2-k4-baseline",
        }
        self.assertEqual(set(PRESETS.keys()), expected_presets)

        for v51_name, exp_budget in (
            ("sparse-cr64-cal-aggq-anchor-22k", "22528"),
            ("sparse-cr64-cal-aggq-anchor-16k", "16384"),
        ):
            p = PRESETS[v51_name]
            self.assertEqual(p.env["EE_SPARSE_AGG_MODE"], "aggq")
            self.assertEqual(p.env["EE_SPARSE_CAL_MODE"], "zscore")
            self.assertEqual(p.env["EE_SPARSE_POOL"], "anchor")
            self.assertEqual(p.env["EE_SPARSE_BUDGET"], exp_budget)
            self.assertEqual(p.env["EE_SPARSE_ADA_THRESH"], "0.0")

        for name, preset in PRESETS.items():
            unknown = set(preset.builder_kwargs) - sig_params
            self.assertEqual(unknown, set(), f"Preset {name} has unknown builder kwargs: {unknown}")
            self.assertGreaterEqual(preset.max_spec_width, 1)
            self.assertIn("--speculative-num-draft-tokens", preset.recommended_sglang_args)

        # Verify v4 fixed-budget sparse paper presets (Anchor-22K, Mean-22K, Mean-16K)
        for v4_name, exp_pool, exp_budget in (
            ("sparse-cr64-anchor-22k", "anchor", "22528"),
            ("sparse-cr64-mean-22k", "mean", "22528"),
            ("sparse-cr64-mean-16k", "mean", "16384"),
        ):
            p = PRESETS[v4_name]
            self.assertTrue(p.builder_kwargs["enable_int4_full_kv"])
            self.assertTrue(p.builder_kwargs["enable_sparse_full_kv"])
            self.assertEqual(p.env["EE_SPARSE_POOL"], exp_pool)
            self.assertEqual(p.env["EE_SPARSE_BUDGET"], exp_budget)
            self.assertEqual(p.env["EE_SPARSE_ADA_THRESH"], "0.0")
            self.assertEqual(p.env["EE_SPARSE_SCORER"], "cr")
            self.assertEqual(p.env["EE_SPARSE_CAL_MODE"], "zscore")
            self.assertEqual(p.env["EE_SPARSE_VAR_MODE"], "sub128")
            self.assertEqual(p.env["EE_SPARSE_SHORT_BYPASS"], "1")

        # Verify B5 Sparse presets enable Mixed-KV + Sparse Full KV + Zero-Overhead Short Bypass
        for b5_name in ("b5-sparse-cr64-badak-256k", "b5-sparse-cr64-badak-office"):
            p = PRESETS[b5_name]
            self.assertTrue(p.builder_kwargs["enable_int4_full_kv"])
            self.assertTrue(p.builder_kwargs["enable_sparse_full_kv"])
            self.assertEqual(p.env["EE_SPARSE_BUDGET"], "16384")
            self.assertEqual(p.env["EE_SPARSE_SCORER"], "cr")
            self.assertEqual(p.env["EE_SPARSE_CAL_MODE"], "zscore")
            self.assertEqual(p.env["EE_SPARSE_ADA_MODE"], "batch")
            self.assertEqual(p.env["EE_SPARSE_SHORT_BYPASS"], "1")

        # Verify B4 Mixed-KV presets activate Sink-128 + Recent-256
        for b4_name in ("b4-mixed-int4-dynk", "b4-mixed-int4-k6-256k"):
            p = PRESETS[b4_name]
            self.assertTrue(p.builder_kwargs["enable_int4_full_kv"])
            self.assertEqual(p.builder_kwargs["int4_full_sink_tokens"], 128)
            self.assertEqual(p.builder_kwargs["int4_full_recent_tokens"], 256)
            self.assertEqual(p.env["EE_INT4_SINK_TOKENS"], "128")
            self.assertEqual(p.env["EE_INT4_RECENT_TOKENS"], "256")

        # Verify preserved B3 Pure INT4 presets stay strictly 0 / 0
        for b3_i4_name in ("b3-int4-k6", "b3-int4-dynk", "b3-int4-k6-256k"):
            p = PRESETS[b3_i4_name]
            self.assertTrue(p.builder_kwargs["enable_int4_full_kv"])
            self.assertEqual(p.builder_kwargs["int4_full_sink_tokens"], 0)
            self.assertEqual(p.builder_kwargs["int4_full_recent_tokens"], 0)
            self.assertEqual(p.env["EE_INT4_SINK_TOKENS"], "0")
            self.assertEqual(p.env["EE_INT4_RECENT_TOKENS"], "0")

        # Verify preserved B3 FP8 lossless preset stays unmodified Target KV
        self.assertFalse(PRESETS["b3-fp8-lossless"].builder_kwargs["enable_int4_full_kv"])

        with self.assertRaises(KeyError):
            get_preset("nonexistent-preset")

    def test_int4_patcher_applies_and_compiles_for_pure_and_mixed_kv(self) -> None:
        """Execute apply_int4_full_kv_patch on synthetic SGLang stub files for both Pure (0/0) and Mixed (128/256)."""
        pool_cfg_stub = (
            "class PoolCfg:\n"
            "    def init(self, model_config, tp_size, kv_size):\n"
            "        if True:\n"
            "            # Full layer per-token memory (bytes)\n"
            "            self._full_per_token = (\n"
            "                model_config.get_num_kv_heads(tp_size)\n"
            "                * (model_config.head_dim + model_config.v_head_dim)\n"
            "                * kv_size\n"
            "            )\n"
        )
        swa_pool_stub = (
            "class SWAKVPool:\n"
            "    def __init__(self, full_kv_pool_class, size, dtype, head_num, head_dim, full_kv_pool_kwargs):\n"
            "        self.full_layer_nums = 7\n"
            "        self.full_kv_pool = full_kv_pool_class(\n"
            "            size=size,\n"
            "            dtype=dtype,\n"
            "            layer_num=self.full_layer_nums,\n"
            "            **full_kv_pool_kwargs,\n"
            "        )\n"
            "    def get_v_head_dim(self):\n"
            "        return self.full_kv_pool.get_value_buffer(self.full_kv_pool.start_layer).shape[\n"
            "            -1\n"
            "        ]\n"
        )
        fi_stub = (
            "class FlashInferAttnBackend:\n"
            "    def _pad(self):\n"
            "        x = dict(\n"
            "            a=dict(\n"
            "                dim=0,\n"
            "            ),\n"
            "        )\n"
            "\n"
            "    def init_forward_metadata_out_graph(\n"
            "        self, forward_batch, in_capture=False\n"
            "    ):\n"
            "        if in_capture:\n"
            "            num_tokens = forward_batch.positions.numel()\n"
            "\n"
            "    def init_forward_metadata(self, forward_batch):\n"
            "        if forward_batch.forward_mode.is_decode_or_idle():\n"
            "            pass\n"
            "\n"
            "    def plan_prefill(self, wrapper_paged, use_sliding_window_kv_pool, bs, spec_info):\n"
            "        wrapper_paged.begin_forward(\n"
            "        )\n"
            "\n"
            "    def plan_decode(self, wrapper_uses_fast_decode_plan, use_sliding_window_kv_pool):\n"
            "        if wrapper_uses_fast_decode_plan:\n"
            "            pass\n"
            "\n"
            "    def forward_extend(self, q, kv_cache, forward_batch, layer, prefill_wrapper_paged, swa_window_left, logits_soft_cap):\n"
            "        if True:\n"
            "            o = prefill_wrapper_paged.forward(\n"
            "            )\n"
            "        else:\n"
            "            if True:\n"
            "                o2, s2 = prefill_wrapper_paged.forward_return_lse(\n"
            "                    q.view(-1, layer.tp_q_head_num, layer.head_dim),\n"
            "                    kv_cache,\n"
            "                    causal=False,\n"
            "                    sm_scale=layer.scaling,\n"
            "                    window_left=swa_window_left,\n"
            "                    logits_soft_cap=logits_soft_cap,\n"
            "                    # Must use _float to avoid device-to-host copy that breaks cuda graph capture.\n"
            "                    k_scale=layer.k_scale_float,\n"
            "                    v_scale=layer.v_scale_float,\n"
            "                )\n"
            "\n"
            "    def forward_decode(self, q, kv_cache, forward_batch, layer, decode_wrapper):\n"
            "        o = decode_wrapper.forward(\n"
            "        )\n"
        )

        for sink_tok, rec_tok in ((0, 0), (128, 256)):
            with tempfile.TemporaryDirectory() as td:
                pkg = Path(td) / "sglang"
                (pkg / "srt/model_executor").mkdir(parents=True)
                (pkg / "srt/mem_cache").mkdir(parents=True)
                (pkg / "srt/layers/attention").mkdir(parents=True)
                (pkg / "srt/model_executor/pool_configurator.py").write_text(pool_cfg_stub, encoding="utf-8")
                (pkg / "srt/mem_cache/swa_memory_pool.py").write_text(swa_pool_stub, encoding="utf-8")
                (pkg / "srt/layers/attention/flashinfer_backend.py").write_text(fi_stub, encoding="utf-8")

                apply_int4_full_kv_patch(pkg, group_size=64, use_fwht_k=True, sink_tokens=sink_tok, recent_tokens=rec_tok)

                swa_out = (pkg / "srt/mem_cache/swa_memory_pool.py").read_text(encoding="utf-8")
                fi_out = (pkg / "srt/layers/attention/flashinfer_backend.py").read_text(encoding="utf-8")
                self.assertIn(f"or '{sink_tok}'", swa_out)
                self.assertIn(f"or '{rec_tok}'", swa_out)
                self.assertIn("GB10MixedInt4FullKVPool", swa_out)
                self.assertIn("GB10MixedInt4FullAttnManager", fi_out)
                self.assertIn("gb10_mixed_varlen_extend", fi_out)
                self.assertIn("len(kv_cache) in (4, 7)", fi_out)
                self.assertIn("max_work=192", fi_out)

                if sink_tok == 128:
                    apply_sparse_full_kv_patch(pkg)
                    fi_sp = (pkg / "srt/layers/attention/flashinfer_backend.py").read_text(encoding="utf-8")
                    self.assertIn("GB10SparseInt4Coordinator", fi_sp)
                    self.assertIn("forward_sparse_mixed", fi_sp)
                    self.assertIn("sync_all_layers_before_step", fi_sp)

    def test_cli_list_presets_and_dry_run_launch(self) -> None:
        proc_list = subprocess.run(
            [sys.executable, "-m", "evolveengine_spark.cli", "list-presets", "--json"],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(SRC_ROOT), **dict()},
            check=True,
        )
        data = json.loads(proc_list.stdout)
        self.assertEqual(set(data.keys()), set(PRESETS.keys()))

        # Ensure configs/presets.json is strictly synchronized with PRESETS
        committed_presets = json.loads((REPO_ROOT / "configs" / "presets.json").read_text(encoding="utf-8"))
        self.assertEqual(committed_presets, data)

        for preset_name, exp_sink, exp_rec, exp_swa, exp_policy in (
            ("b3-int4-k6", "0", "0", "0.25", None),
            ("b4-mixed-int4-dynk", "128", "256", "0.16", "auto"),
            ("b4-mixed-int4-k6-256k", "128", "256", "0.12", "fixed_6"),
        ):
            proc_launch = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evolveengine_spark.cli",
                    "launch",
                    "--preset",
                    preset_name,
                    "--model-path",
                    "XHToken/Spark-X2.6-1.7B-FP8",
                    "--draft-model-path",
                    "/tmp/dspark-bridge",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env={"PYTHONPATH": str(SRC_ROOT), **dict()},
                check=True,
            )
            launch_spec = json.loads(proc_launch.stdout)
            self.assertEqual(launch_spec["preset"], preset_name)
            self.assertIn("--speculative-algorithm", launch_spec["cmd"])
            self.assertIn("DSPARK", launch_spec["cmd"])
            self.assertEqual(launch_spec["env_overrides"]["EE_SKIP_MIXED_MAX_TOKENS"], "384")
            self.assertEqual(launch_spec["env_overrides"]["EE_INT4_SINK_TOKENS"], exp_sink)
            self.assertEqual(launch_spec["env_overrides"]["EE_INT4_RECENT_TOKENS"], exp_rec)
            swa_idx = launch_spec["cmd"].index("--swa-full-tokens-ratio")
            self.assertEqual(launch_spec["cmd"][swa_idx + 1], exp_swa)
            if exp_policy is not None:
                self.assertEqual(launch_spec["env_overrides"]["EE_DYNK_POLICY"], exp_policy)

    def test_cli_entry_returns_zero(self) -> None:
        self.assertEqual(cli_main(["list-presets"]), 0)

    def test_repro_manifest_and_deploy_scripts_valid(self) -> None:
        manifest = json.loads((REPO_ROOT / "configs" / "repro_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest["layer_1_sglang_cli_flags"]), 15)
        self.assertGreaterEqual(len(manifest["layer_2_environment_variables"]), 19)
        self.assertGreaterEqual(len(manifest["layer_3_overlay_builder_toggles"]), 26)
        self.assertIn("mixed_precision_exact_sidecar_opt011", manifest["layer_4_internal_constants"])
        self.assertIn("OPT-013_V3_EXTEND_W288_CHUNK16K", manifest["excluded_rejected_experiments"])

        deploy_dir = REPO_ROOT / "deploy"
        for sh_name in (
            "run_sparse_cr64_anchor_22k.sh",
            "run_sparse_cr64_mean_22k.sh",
            "run_sparse_cr64_mean_16k.sh",
            "run_b5_sparse_cr64_badak_256k.sh",
            "run_b5_sparse_cr64_badak_office.sh",
            "run_b4_mixed_int4_dynk.sh",
            "run_b4_mixed_int4_k6_256k.sh",
            "run_b3_fp8_lossless.sh",
            "run_b3_int4_k6.sh",
            "run_b3_int4_dynk.sh",
            "run_b3_int4_k6_256k.sh",
        ):
            fp = deploy_dir / sh_name
            self.assertTrue(fp.is_file(), f"Missing deploy script {sh_name}")
            raw = fp.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF line endings found in {sh_name}; must be LF for Linux bash")
            txt = raw.decode("utf-8")
            self.assertIn("prepare_draft_width_bridge.py", txt)
            self.assertIn("evolveengine_spark.cli launch", txt)

        # Verify width bridge helper updates block_size/gamma without modifying source
        sys.path.insert(0, str(deploy_dir))
        from prepare_draft_width_bridge import make_width_bridge

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_draft"
            src.mkdir()
            (src / "config.json").write_text(
                json.dumps({"block_size": 7, "gamma": 7, "dflash_config": {"block_size": 7}}),
                encoding="utf-8",
            )
            (src / "model.safetensors").write_bytes(b"stub")
            out = Path(td) / "out_k6"
            try:
                make_width_bridge(src, 6, out)
                cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["block_size"], 6)
                self.assertEqual(cfg["gamma"], 6)
                self.assertEqual(cfg["dflash_config"]["block_size"], 6)
            except OSError:
                # Windows non-admin symlink permission restriction; config.json update still verified before symlink
                cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["block_size"], 6)
                self.assertEqual(cfg["gamma"], 6)


if __name__ == "__main__":
    unittest.main()
