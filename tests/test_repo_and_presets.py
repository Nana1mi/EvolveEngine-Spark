"""CPU-safe verification suite for EvolveEngine-Spark packaging, presets, syntax, and CLI."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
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
from evolveengine_spark.probe_hooks import CLEAN_PROBE_PY


class TestRepoIntegrity(unittest.TestCase):
    def test_all_python_files_compile_cleanly(self) -> None:
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 18)
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))
            compile(src, str(path), "exec")

    def test_embedded_probe_source_compiles(self) -> None:
        compile(CLEAN_PROBE_PY, "<CLEAN_PROBE_PY>", "exec")

    def test_all_builder_copied_runtime_files_exist(self) -> None:
        builder_src = (PKG_ROOT / "builder.py").read_text(encoding="utf-8")
        referenced = sorted(set(re.findall(r'(?:HARNESS_DIR|RUNTIME_DIR)\s*/\s*"([^"]+\.py)"', builder_src)))
        self.assertGreaterEqual(len(referenced), 11)
        for fname in referenced:
            self.assertTrue((RUNTIME_ROOT / fname).is_file(), f"Missing runtime module: {fname}")

    def test_no_hardcoded_lab_paths_or_private_ips(self) -> None:
        bad_pattern = re.compile(r"(/home/tier/|/data/models/|192\.168\.\d+\.\d+)")
        for path in list(SRC_ROOT.rglob("*.py")) + list((REPO_ROOT / "configs").rglob("*.json")) + list((REPO_ROOT / "tests").rglob("*.py")):
            if path.name == "test_repo_and_presets.py":
                continue
            txt = path.read_text(encoding="utf-8")
            self.assertIsNone(bad_pattern.search(txt), f"Unexpected private path/IP in {path}")

    def test_presets_match_builder_signature(self) -> None:
        import inspect

        sig_params = set(inspect.signature(build_stage_a_engine_overlay).parameters) - {"dest"}
        self.assertIn("b3-fp8-lossless", PRESETS)
        self.assertIn("b3-int4-k6", PRESETS)
        self.assertIn("b3-int4-dynk", PRESETS)
        for name, preset in PRESETS.items():
            unknown = set(preset.builder_kwargs) - sig_params
            self.assertEqual(unknown, set(), f"Preset {name} has unknown builder kwargs: {unknown}")
            self.assertGreaterEqual(preset.max_spec_width, 1)
            self.assertIn(f"--speculative-num-draft-tokens", preset.recommended_sglang_args)

        with self.assertRaises(KeyError):
            get_preset("nonexistent-preset")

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

        proc_launch = subprocess.run(
            [
                sys.executable,
                "-m",
                "evolveengine_spark.cli",
                "launch",
                "--preset",
                "b3-int4-k6",
                "--model-path",
                "XHToken/Spark-X2.6-1.7B-FP8",
                "--draft-model-path",
                "/tmp/dspark-k6",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(SRC_ROOT), **dict()},
            check=True,
        )
        launch_spec = json.loads(proc_launch.stdout)
        self.assertEqual(launch_spec["preset"], "b3-int4-k6")
        self.assertIn("--speculative-algorithm", launch_spec["cmd"])
        self.assertIn("DSPARK", launch_spec["cmd"])
        self.assertEqual(launch_spec["env_overrides"]["EE_SKIP_MIXED_MAX_TOKENS"], "384")

    def test_cli_entry_returns_zero(self) -> None:
        self.assertEqual(cli_main(["list-presets"]), 0)

    def test_repro_manifest_and_deploy_scripts_valid(self) -> None:
        manifest = json.loads((REPO_ROOT / "configs" / "repro_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest["layer_1_sglang_cli_flags"]), 15)
        self.assertGreaterEqual(len(manifest["layer_2_environment_variables"]), 15)
        self.assertGreaterEqual(len(manifest["layer_3_overlay_builder_toggles"]), 24)

        deploy_dir = REPO_ROOT / "deploy"
        for sh_name in (
            "run_b3_fp8_lossless.sh",
            "run_b3_int4_k6.sh",
            "run_b3_int4_dynk.sh",
            "run_b3_int4_k6_256k.sh",
        ):
            fp = deploy_dir / sh_name
            self.assertTrue(fp.is_file(), f"Missing deploy script {sh_name}")
            txt = fp.read_text(encoding="utf-8")
            self.assertIn("prepare_draft_width_bridge.py", txt)
            self.assertIn("evolveengine_spark.cli launch", txt)

        # Verify width bridge helper updates block_size/gamma without modifying source
        import tempfile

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
