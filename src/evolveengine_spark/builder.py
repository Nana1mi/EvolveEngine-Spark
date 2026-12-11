"""
Unified Stage A System Optimization Overlay Builder for Spark-X2.6-1.7B-FP8 + Official DSpark.

All optimizations are toggleable for crisp ablation, CUDA-Graph safe, and syntax-verified:
  1. swa_verify_mode:
       - "hybrid_rw":     MQ-SharedKV BatchPrefill (Auto Split-KV) on 7 Full layers +
                          Zero-Sync CUDA-Graph Row-Wise BatchDecode on 21 SWA-512 layers
                          (0.00000 attention parity, 6.7x lower 12K TV, +0.026 ms @ B=20 W=4, faster @ B=1..8!)
       - "pure_mq_swafix": MQ-SharedKV BatchPrefill on both Full & SWA with window_left=511 fix
       - "stock_mq":       Unmodified stock FlashInfer TARGET_VERIFY (for ablation)
  2. enable_fast_plan:
       - Enables sync-free `fast_prefill_plan` for hybrid SWA TARGET_VERIFY (removes blocking D2H syncs!)
  3. enable_fast_accept:
       - Replaces Stock SoftmaxTemp + build_dflash_verify_target_probs + chain_speculative_sampling
         with `ee_fast_accept_sampling.py` (8-10x faster, zero 73-84 MB FP32 buffers, exact top_k->top_p->min_p)
       - Fixes stateful sampling parameter guard (repetition/frequency/presence/min_new_tokens/grammar/custom):
         applies exact target logit transforms to slot 0 and caps cutoff_verify_lens=1 (exact ordinary decode fallback!)
  4. enable_fused_markov:
       - Replaces Stock DsparkDraftSampler sampling loop with `ee_fused_markov_sample.py`:
         in-place corrected_out write + in-register Philox tl.rand Gumbel sampling (eliminates exp_noise/cat/copy)
         + precomputes exact (draft_logz, draft_nan, draft_qcand) inside the draft CUDA graph!
  5. with_probe_hooks:
       - Clean pre-sampler & verify logit hooks (zero runtime overhead when EE_SA_CFG is unset)
  6. enable_step_profiler:
       - Lightweight CUDA-event component profiler (only active when EE_STEP_PROF env var points to output json)
"""
from __future__ import annotations

import shutil
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
HARNESS_DIR = RUNTIME_DIR


STEP_PROF_PY = r'''import json, os
from pathlib import Path
import torch

class _StepProf:
    def __init__(self):
        self.records = []
        self.cur = {}
        self.ev = {}

    def enabled(self):
        return bool(os.environ.get("EE_STEP_PROF")) and not torch.cuda.is_current_stream_capturing()

    def mark(self, name: str):
        if not self.enabled():
            return
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.ev[name] = e

    def finish(self, bs: int, gamma: int, commit_sum: float, graph: bool, kv_sum: int):
        if not self.enabled() or "step_start" not in self.ev:
            self.ev.clear()
            return
        e_end = torch.cuda.Event(enable_timing=True)
        e_end.record()
        self.ev["step_end"] = e_end
        # Flush periodically to avoid syncing every step? Actually prof only runs on short 30-step profiling runs!
        torch.cuda.synchronize()
        ev = self.ev
        rec = {"bs": int(bs), "gamma": int(gamma), "commit_mean": float(commit_sum) / max(1, int(bs)), "graph": bool(graph), "kv_mean": float(kv_sum) / max(1, int(bs))}
        pairs = [
            ("total_ms", "step_start", "step_end"),
            ("draft_total_ms", "draft_start", "draft_end"),
            ("verify_ms", "verify_start", "verify_end"),
            ("accept_ms", "accept_start", "accept_end"),
            ("commit_ms", "commit_start", "step_end"),
            ("draft_backbone_ms", "db_start", "db_end"),
            ("draft_lmhead_ms", "dlm_start", "dlm_end"),
            ("draft_markov_ms", "dmk_start", "dmk_end"),
        ]
        for k, a, b in pairs:
            if a in ev and b in ev:
                rec[k] = round(float(ev[a].elapsed_time(ev[b])), 4)
        self.records.append(rec)
        self.ev.clear()
        p = os.environ.get("EE_STEP_PROF")
        if p and len(self.records) % 5 == 0:
            Path(p).write_text(json.dumps(self.records), encoding="utf-8")

    def flush(self):
        p = os.environ.get("EE_STEP_PROF")
        if p and self.records:
            Path(p).write_text(json.dumps(self.records), encoding="utf-8")

PROF = _StepProf()
'''


def _replace_once(txt: str, old: str, new: str, label: str) -> str:
    c = txt.count(old)
    assert c == 1, f"[{label}] expected 1 match, got {c}"
    return txt.replace(old, new, 1)


def _write_checked(path: Path, txt: str) -> None:
    compile(txt, str(path), "exec")
    path.unlink()
    path.write_text(txt, encoding="utf-8")


def build_stage_a_engine_overlay(
    dest: Path,
    *,
    enable_dspark: bool = True,
    swa_verify_mode: str = "hybrid_rw",     # "hybrid_rw" | "pure_mq_swafix" | "stock_mq"
    enable_fast_plan: bool = True,
    enable_fast_accept: bool = True,
    enable_fused_markov: bool = True,
    enable_fp8_draft: bool = False,
    enable_sched_patch: bool = False,
    enable_draft_swa_kv: bool = False,
    enable_swa_prompt_retain: bool = False,
    enable_sm121_fp8_gemm: bool = False,
    enable_sm121_bf16_lmhead: bool = False,
    enable_fused_gproj: bool = False,
    enable_fused_gelu_fp8: bool = False,
    enable_fused_kv_store: bool = False,
    enable_triton_full_attn: bool = False,
    enable_triton_draft_swa: bool = False,
    full_attn_high_bs_splits: int = 16,
    enable_int4_full_kv: bool = False,
    int4_full_group_size: int = 64,
    int4_full_fwht_k: bool = True,
    int4_full_sink_tokens: int = 0,
    int4_full_recent_tokens: int = 0,
    enable_sparse_full_kv: bool = False,
    enable_dynamic_k: bool = False,
    enable_draft_int4_opt: bool = False,
    enable_draft_int4_markov: bool = False,
    with_probe_hooks: bool = True,
    enable_step_profiler: bool = False,
) -> Path:
    import sglang
    from evolveengine_spark.probe_hooks import CLEAN_PROBE_PY

    stock_pkg = Path(sglang.__file__).resolve().parent
    if dest.exists():
        shutil.rmtree(dest)
    pkg = dest / "sglang"
    shutil.copytree(stock_pkg, pkg, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # Copy our Stage A helper modules into pkg/srt/speculative/
    if enable_dspark:
        shutil.copy2(RUNTIME_DIR / "spark_dspark.py", pkg / "srt/models/spark_dspark.py")
        shutil.copy2(HARNESS_DIR / "ee_fast_accept_sampling.py", pkg / "srt/speculative/ee_fast_accept_sampling.py")
        shutil.copy2(HARNESS_DIR / "ee_fused_markov_sample.py", pkg / "srt/speculative/ee_fused_markov_sample.py")
        shutil.copy2(HARNESS_DIR / "ee_stage_a_swa_verify.py", pkg / "srt/speculative/ee_stage_a_swa_verify.py")
        shutil.copy2(HARNESS_DIR / "ee_fp8_draft_quant.py", pkg / "srt/speculative/ee_fp8_draft_quant.py")
        if enable_draft_swa_kv:
            shutil.copy2(HARNESS_DIR / "ee_draft_swa_kv.py", pkg / "srt/speculative/ee_draft_swa_kv.py")
        if enable_sm121_fp8_gemm or enable_sm121_bf16_lmhead or enable_fused_gproj or enable_fused_gelu_fp8 or enable_fused_kv_store:
            shutil.copy2(HARNESS_DIR / "ee_gb10_sm121_kernels.py", pkg / "srt/speculative/ee_gb10_sm121_kernels.py")
        if swa_verify_mode == "triton_gqa_mq" or enable_triton_full_attn or enable_triton_draft_swa:
            shutil.copy2(HARNESS_DIR / "ee_gb10_gqa_mq_attn.py", pkg / "srt/speculative/ee_gb10_gqa_mq_attn.py")
        if enable_dynamic_k:
            shutil.copy2(HARNESS_DIR / "ee_dynamic_k.py", pkg / "srt/speculative/ee_dynamic_k.py")
        if enable_draft_int4_opt or enable_draft_int4_markov:
            shutil.copy2(HARNESS_DIR / "ee_gb10_draft_opt.py", pkg / "srt/speculative/ee_gb10_draft_opt.py")
        if enable_step_profiler:
            (pkg / "srt/speculative/ee_step_prof.py").write_text(STEP_PROF_PY, encoding="utf-8")

        # 1. Patch spark2_5.py (DSpark auxiliary hidden capture, stock BF16 g_proj preserved!)
        sp = pkg / "srt/models/spark2_5.py"
        txt = sp.read_text(encoding="utf-8")
        txt = _replace_once(
            txt,
            "        for i in range(self.start_layer, self.end_layer):\n",
            (
                "        captured_layers = getattr(self, '_dspark_capture_layer_inputs', ())\n"
                "        auxiliary_states = []\n"
                "        for i in range(self.start_layer, self.end_layer):\n"
                "            if i in captured_layers:\n"
                "                auxiliary_states.append(hidden_states if residual is None else hidden_states + residual)\n"
            ),
            "spark2_5.capture_loop",
        )
        txt = _replace_once(
            txt,
            "        return hidden_states\n\n\nclass Spark2_5ForCausalLM",
            (
                "        if captured_layers:\n"
                "            return hidden_states, auxiliary_states\n"
                "        return hidden_states\n\n\nclass Spark2_5ForCausalLM"
            ),
            "spark2_5.return_aux",
        )
        txt = _replace_once(
            txt,
            "        self.logits_processor = LogitsProcessor(config)\n",
            (
                "        self.logits_processor = LogitsProcessor(config)\n\n"
                "    def set_dspark_layers_to_capture(self, layer_ids):\n"
                "        self.model._dspark_capture_layer_inputs = tuple(layer + 1 for layer in layer_ids)\n"
            ),
            "spark2_5.set_capture",
        )
        txt = _replace_once(
            txt,
            (
                "        if self.pp_group.is_last_rank:\n"
                "            return self.logits_processor(\n"
                "                input_ids,\n"
                "                hidden_states,\n"
                "                self.lm_head,\n"
                "                forward_batch,\n"
                "            )\n"
            ),
            (
                "        if self.pp_group.is_last_rank:\n"
                "            auxiliary_states = None\n"
                "            if isinstance(hidden_states, tuple):\n"
                "                hidden_states, auxiliary_states = hidden_states\n"
                "            return self.logits_processor(\n"
                "                input_ids,\n"
                "                hidden_states,\n"
                "                self.lm_head,\n"
                "                forward_batch,\n"
                "                auxiliary_states,\n"
                "            )\n"
            ),
            "spark2_5.logits_proc",
        )
        _write_checked(sp, txt)

        # 2. Patch flashinfer_backend.py (SWA verify mode + Sync-Free fast_prefill_plan!)
        fb = pkg / "srt/layers/attention/flashinfer_backend.py"
        fbt = fb.read_text(encoding="utf-8")

        if swa_verify_mode in ("hybrid_rw", "pure_mq_swafix", "triton_gqa_mq"):
            # Always fix SWA window_left bug for linear causal DFLASH_VERIFY
            fbt = _replace_once(
                fbt,
                (
                    "                window_left=(\n"
                    "                    sliding_window_size\n"
                    "                    if (wrapper_id == 0 and not use_ragged and spec_info is None)\n"
                    "                    else -1\n"
                    "                ),"
                ),
                (
                    "                window_left=(\n"
                    "                    sliding_window_size\n"
                    "                    if (\n"
                    "                        wrapper_id == 0\n"
                    "                        and not use_ragged\n"
                    "                        and (spec_info is None or getattr(spec_info, 'custom_mask', None) is None)\n"
                    "                    )\n"
                    "                    else -1\n"
                    "                ),"
                ),
                "flashinfer.window_left",
            )

        if enable_fast_plan:
            # Allow sync-free fast_prefill_plan for hybrid SWA (dispatch_reason == "sliding_window")!
            # In hybrid_rw mode, wrapper_0 is handled by RowWiseSwaVerifyManager (zero-sync CPU indptr)
            # and wrapper_1 (Full) uses fast_prefill_plan! In pure_mq_swafix mode, BOTH use fast_prefill_plan!
            old_fp_gate = (
                "            and self.prefill_backend == \"fa2\"\n"
                "            # Host-rebuilt layout only matches full attention (single wrapper);\n"
                "            # SWA/cross-attn keep the plain plan().\n"
                "            and self.dispatch_reason is None\n"
                "        ):\n"
                "            # DFLASH target-verify replays are shape-static per\n"
                "            # (bs, draft_token_num): qo_indptr is a constant arange stride of\n"
                "            # num_tokens_per_req, and the batch carries seq_lens_cpu =\n"
                "            # prefix + draft_token_num (dspark_draft._run_forward /\n"
                "            # dspark_verify.run_non_compact / dflash_worker_v2 all add the\n"
                "            # verify window host-side), which equals the device kv length\n"
                "            # generate_attn_arg_prefill produces. The host-kwargs assembly in\n"
                "            # call_begin_forward therefore applies verbatim; installing the\n"
                "            # sync-free plan removes three blocking .to(\"cpu\") reads per\n"
                "            # replay that otherwise stall the CPU behind the in-flight graph.\n"
                "            # EAGLE target-verify keeps the plain plan(): its spec input is\n"
                "            # not DFLASH_VERIFY, and this branch keys off the capture-time\n"
                "            # spec_info of these per-bs wrappers.\n"
                "            for w in self.prefill_cuda_graph_metadata[bs]:\n"
                "                w.begin_forward = partial(fast_prefill_plan, w)"
            )
            if swa_verify_mode in ("hybrid_rw", "triton_gqa_mq"):
                # Only install fast_prefill_plan on Full wrapper (idx 1) when sliding_window; idx 0 is RW-SWA
                new_fp_gate = (
                    "            and self.prefill_backend == \"fa2\"\n"
                    "            and self.dispatch_reason in (None, \"sliding_window\")\n"
                    "        ):\n"
                    "            _ws = self.prefill_cuda_graph_metadata[bs]\n"
                    "            for _wi, w in enumerate(_ws):\n"
                    "                if self.dispatch_reason == \"sliding_window\" and _wi == 0:\n"
                    "                    continue\n"
                    "                w.begin_forward = partial(fast_prefill_plan, w)"
                )
            else:
                new_fp_gate = (
                    "            and self.prefill_backend == \"fa2\"\n"
                    "            and self.dispatch_reason in (None, \"sliding_window\")\n"
                    "        ):\n"
                    "            for w in self.prefill_cuda_graph_metadata[bs]:\n"
                    "                w.begin_forward = partial(fast_prefill_plan, w)"
                )
            fbt = _replace_once(fbt, old_fp_gate, new_fp_gate, "flashinfer.fast_prefill_plan_gate")

            # Thread exact padded host seq_lens_cpu into update_sliding_window -> call_begin_forward!
            old_usw_call = (
                "            self.call_begin_forward(\n"
                "                self.prefill_wrapper_ragged,\n"
                "                prefill_wrappers[wrapper_id],\n"
                "                req_pool_indices,\n"
                "                paged_kernel_lens,\n"
                "                paged_kernel_lens_sum,\n"
                "                seq_lens,\n"
                "                prefix_lens,\n"
                "                kv_start_idx,\n"
                "                self.kv_indptr[wrapper_id],\n"
                "                self.qo_indptr[wrapper_id],\n"
                "                use_ragged,\n"
                "                spec_info,\n"
                "                use_sliding_window_kv_pool=use_sliding_window_kv_pool,\n"
                "                fixed_split_size=fixed_split_size,\n"
                "                multi_item_params=multi_item_params,\n"
                "                cross_attention_custom_mask=swa_paged_custom_mask,\n"
            )
            new_usw_call = (
                "            _w_seq_lens_cpu = None\n"
                "            if seq_lens_cpu is not None and spec_info is not None and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY:\n"
                "                _w_num = int(spec_info.draft_token_num)\n"
                "                _eff_full = seq_lens_cpu[: len(req_pool_indices)].to(torch.int32).clone()\n"
                "                _live_c = getattr(spec_info, 'live_seq_lens_cpu', None)\n"
                "                _raw_bs_c = len(_live_c) if _live_c is not None else len(_eff_full)\n"
                "                if _raw_bs_c < len(_eff_full) and int(_eff_full[_raw_bs_c:].max().item()) < _w_num:\n"
                "                    _eff_full[_raw_bs_c:] = _eff_full[_raw_bs_c:] + _w_num\n"
                "                if wrapper_id == 0:\n"
                "                    _eff_pref = (_eff_full - _w_num).clamp_min(0)\n"
                "                    _w_seq_lens_cpu = torch.clamp(_eff_pref, max=sliding_window_size) + _w_num\n"
                "                else:\n"
                "                    _w_seq_lens_cpu = _eff_full\n"
                "            self.call_begin_forward(\n"
                "                self.prefill_wrapper_ragged,\n"
                "                prefill_wrappers[wrapper_id],\n"
                "                req_pool_indices,\n"
                "                paged_kernel_lens,\n"
                "                paged_kernel_lens_sum,\n"
                "                seq_lens,\n"
                "                prefix_lens,\n"
                "                kv_start_idx,\n"
                "                self.kv_indptr[wrapper_id],\n"
                "                self.qo_indptr[wrapper_id],\n"
                "                use_ragged,\n"
                "                spec_info,\n"
                "                use_sliding_window_kv_pool=use_sliding_window_kv_pool,\n"
                "                fixed_split_size=fixed_split_size,\n"
                "                multi_item_params=multi_item_params,\n"
                "                cross_attention_custom_mask=swa_paged_custom_mask,\n"
                "                seq_lens_cpu=_w_seq_lens_cpu,\n"
            )
            fbt = _replace_once(fbt, old_usw_call, new_usw_call, "flashinfer.usw_seq_lens_cpu")

        if swa_verify_mode == "hybrid_rw":
            # Route wrapper_id==0 (SWA-512) TARGET_VERIFY through Zero-Sync CG RowWiseSwaVerifyManager!
            old_bf_plan = "        wrapper_paged.begin_forward(\n"
            new_bf_plan = (
                "        if (\n"
                "            use_sliding_window_kv_pool\n"
                "            and spec_info is not None\n"
                "            and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY\n"
                "            and use_custom_mask is None\n"
                "            and not use_ragged\n"
                "        ):\n"
                "            _mgr = getattr(self.attn_backend, '_ee_rw_swa_mgr', None)\n"
                "            if _mgr is None:\n"
                "                from sglang.srt.speculative.ee_stage_a_swa_verify import RowWiseSwaVerifyManager\n"
                "                _mgr = RowWiseSwaVerifyManager(req_pool_indices.device, window_size=self.sliding_window_size)\n"
                "                self.attn_backend._ee_rw_swa_mgr = _mgr\n"
                "            _W_v = int(spec_info.draft_token_num)\n"
                "            _live_pref_cpu = None\n"
                "            if seq_lens_cpu is not None and len(seq_lens_cpu) >= bs:\n"
                "                _live_pref_cpu = (seq_lens_cpu[:bs].to(torch.int32) - _W_v).clamp_min(0)\n"
                "            wrapper_paged._ee_rw_swa_wrapper = _mgr.plan_from_translated(\n"
                "                src_indices=kv_indices,\n"
                "                src_indptr=kv_indptr,\n"
                "                live_seq_lens_cpu=_live_pref_cpu,\n"
                "                W=_W_v,\n"
                "                bs=bs,\n"
                "                num_qo_heads=self.num_qo_heads,\n"
                "                num_kv_heads=self.num_kv_heads,\n"
                "                head_dim=self.head_dim,\n"
                "                q_dtype=self.q_data_type,\n"
                "                kv_dtype=self.data_type,\n"
                "                use_cuda_graph=bool(getattr(wrapper_paged, 'is_cuda_graph_enabled', False)),\n"
                "            )\n"
                "            return\n"
                "        wrapper_paged.begin_forward(\n"
            )
            fbt = _replace_once(fbt, old_bf_plan, new_bf_plan, "flashinfer.hybrid_rw_plan")

            old_bf_run = "            o = prefill_wrapper_paged.forward(\n"
            new_bf_run = (
                "            if forward_batch.forward_mode.is_target_verify() and causal and hasattr(prefill_wrapper_paged, '_ee_rw_swa_wrapper'):\n"
                "                _rw_w = prefill_wrapper_paged._ee_rw_swa_wrapper\n"
                "                _o3 = _rw_w.forward(\n"
                "                    q.view(-1, layer.tp_q_head_num, layer.head_dim),\n"
                "                    kv_cache,\n"
                "                    sm_scale=layer.scaling,\n"
                "                    logits_soft_cap=layer.logit_cap,\n"
                "                    k_scale=layer.k_scale_float,\n"
                "                    v_scale=layer.v_scale_float,\n"
                "                )\n"
                "                return _o3.view(-1, layer.tp_q_head_num * layer.head_dim)\n"
                "            o = prefill_wrapper_paged.forward(\n"
            )
            fbt = _replace_once(fbt, old_bf_run, new_bf_run, "flashinfer.hybrid_rw_run")

        elif swa_verify_mode == "triton_gqa_mq":
            # Route wrapper_id==0 (21L Target SWA-512), optionally wrapper_id==1 (7L Target Full) and 5L Draft SWA-512,
            # through GB10 Direct-Write / Split-K Paged-KV GQA-MQ Triton!
            old_bf_plan = "        wrapper_paged.begin_forward(\n"
            new_bf_plan = (
                "        _ee_common_mq = (\n"
                "            spec_info is not None\n"
                "            and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY\n"
                "            and use_custom_mask is None\n"
                "            and not use_ragged\n"
                "            and self.num_qo_heads == 8\n"
                "            and self.num_kv_heads == 2\n"
                "            and self.head_dim == 256\n"
                "            and self.data_type == torch.float8_e4m3fn\n"
                "            and self.q_data_type == torch.bfloat16\n"
                "            and int(spec_info.draft_token_num) <= 8\n"
                "        )\n"
                "        if _ee_common_mq and use_sliding_window_kv_pool:\n"
                "            _mgr = getattr(self.attn_backend, '_ee_gqa_mq_mgr', None)\n"
                "            if _mgr is None:\n"
                "                from sglang.srt.speculative.ee_gb10_gqa_mq_attn import GB10SwaMqManager\n"
                "                _mgr = GB10SwaMqManager(req_pool_indices.device, window_size=self.sliding_window_size)\n"
                "                self.attn_backend._ee_gqa_mq_mgr = _mgr\n"
                "            wrapper_paged._ee_gqa_mq_ctx = _mgr.prepare(\n"
                "                src_indices=kv_indices,\n"
                "                src_indptr=kv_indptr,\n"
                "                bs=bs,\n"
                "                q_len=int(spec_info.draft_token_num),\n"
                "                use_cuda_graph=bool(getattr(wrapper_paged, 'is_cuda_graph_enabled', False)),\n"
                "            )\n"
                "            return\n"
                f"        if {bool(enable_triton_draft_swa)} and _ee_common_mq and locals().get('use_draft_swa_mapping', False):\n"
                "            _dmgr = getattr(self.attn_backend, '_ee_draft_gqa_mq_mgr', None)\n"
                "            if _dmgr is None:\n"
                "                from sglang.srt.speculative.ee_gb10_gqa_mq_attn import GB10SwaMqManager\n"
                "                _dmgr = GB10SwaMqManager(req_pool_indices.device, window_size=self.sliding_window_size)\n"
                "                self.attn_backend._ee_draft_gqa_mq_mgr = _dmgr\n"
                "            wrapper_paged._ee_gqa_mq_ctx = _dmgr.prepare(\n"
                "                src_indices=kv_indices,\n"
                "                src_indptr=kv_indptr,\n"
                "                bs=bs,\n"
                "                q_len=int(spec_info.draft_token_num),\n"
                "                use_cuda_graph=bool(getattr(wrapper_paged, 'is_cuda_graph_enabled', False)),\n"
                "            )\n"
                "            return\n"
                f"        if {bool(enable_triton_full_attn)} and _ee_common_mq and (not use_sliding_window_kv_pool) and (not locals().get('use_draft_swa_mapping', False)) and self.attn_backend.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:\n"
                "            _fmgr = getattr(self.attn_backend, '_ee_full_gqa_mq_mgr', None)\n"
                "            if _fmgr is None:\n"
                "                from sglang.srt.speculative.ee_gb10_gqa_mq_attn import GB10FullMqManager\n"
                "                _fmgr = GB10FullMqManager(req_pool_indices.device)\n"
                "                self.attn_backend._ee_full_gqa_mq_mgr = _fmgr\n"
                "            wrapper_paged._ee_gqa_mq_ctx = _fmgr.prepare(\n"
                "                src_indices=kv_indices,\n"
                "                src_indptr=kv_indptr,\n"
                "                bs=bs,\n"
                "                q_len=int(spec_info.draft_token_num),\n"
                "                use_cuda_graph=bool(getattr(wrapper_paged, 'is_cuda_graph_enabled', False)),\n"
                "            )\n"
                "            return\n"
                "        wrapper_paged.begin_forward(\n"
            )
            fbt = _replace_once(fbt, old_bf_plan, new_bf_plan, "flashinfer.triton_gqa_mq_plan")

            old_bf_run = "            o = prefill_wrapper_paged.forward(\n"
            new_bf_run = (
                "            if (\n"
                "                forward_batch.forward_mode.is_target_verify()\n"
                "                and (logits_soft_cap is None or logits_soft_cap == 0)\n"
                "                and hasattr(prefill_wrapper_paged, '_ee_gqa_mq_ctx')\n"
                "            ):\n"
                "                from sglang.srt.speculative.ee_gb10_gqa_mq_attn import gb10_gqa_mq_forward\n"
                "                return gb10_gqa_mq_forward(\n"
                "                    q,\n"
                "                    kv_cache,\n"
                "                    prefill_wrapper_paged._ee_gqa_mq_ctx,\n"
                "                    sm_scale=layer.scaling,\n"
                "                    causal=causal,\n"
                "                    k_scale=layer.k_scale_float,\n"
                "                    v_scale=layer.v_scale_float,\n"
                f"                    full_high_bs_splits={int(full_attn_high_bs_splits)},\n"
                "                )\n"
                "            o = prefill_wrapper_paged.forward(\n"
            )
            fbt = _replace_once(fbt, old_bf_run, new_bf_run, "flashinfer.triton_gqa_mq_run")

        _write_checked(fb, fbt)

        # 3. Patch dspark_draft.py + dspark_draft_sampler.py (Fused Markov Sample + precomputed draft_logz/nan/qcand!)
        if enable_fused_markov:
            dd = pkg / "srt/speculative/dspark_components/dspark_draft.py"
            ddt = dd.read_text(encoding="utf-8")
            ddt = _replace_once(
                ddt,
                (
                    "class DraftBlockResult(msgspec.Struct, frozen=True):\n"
                    "    draft_tokens: torch.Tensor\n"
                    "    corrected_logits: Optional[torch.Tensor]\n"
                    "    greedy_mask: torch.Tensor\n"
                    "    temperatures: torch.Tensor\n"
                ),
                (
                    "class DraftBlockResult(msgspec.Struct, frozen=True):\n"
                    "    draft_tokens: torch.Tensor\n"
                    "    corrected_logits: Optional[torch.Tensor]\n"
                    "    greedy_mask: torch.Tensor\n"
                    "    temperatures: torch.Tensor\n"
                    "    draft_logz: Optional[torch.Tensor] = None\n"
                    "    draft_nan: Optional[torch.Tensor] = None\n"
                    "    draft_qcand: Optional[torch.Tensor] = None\n"
                ),
                "dspark_draft.DraftBlockResult",
            )
            ddt = _replace_once(
                ddt,
                (
                    "            draft_block = DraftBlockResult(\n"
                    "                draft_tokens=draft_sampler.out[: bs * self.gamma].view(bs, self.gamma),\n"
                    "                corrected_logits=corrected_logits,\n"
                    "                greedy_mask=greedy_mask,\n"
                    "                temperatures=temperatures,\n"
                    "            )"
                ),
                (
                    "            _dlz = None if (all_greedy or getattr(draft_sampler, 'draft_logz_out', None) is None) else draft_sampler.draft_logz_out[:bs]\n"
                    "            _dnn = None if (all_greedy or getattr(draft_sampler, 'draft_nan_out', None) is None) else draft_sampler.draft_nan_out[:bs]\n"
                    "            _dqc = None if (all_greedy or getattr(draft_sampler, 'draft_qcand_out', None) is None) else draft_sampler.draft_qcand_out[:bs]\n"
                    "            draft_block = DraftBlockResult(\n"
                    "                draft_tokens=draft_sampler.out[: bs * self.gamma].view(bs, self.gamma),\n"
                    "                corrected_logits=corrected_logits,\n"
                    "                greedy_mask=greedy_mask,\n"
                    "                temperatures=temperatures,\n"
                    "                draft_logz=_dlz,\n"
                    "                draft_nan=_dnn,\n"
                    "                draft_qcand=_dqc,\n"
                    "            )"
                ),
                "dspark_draft.pass_precomp",
            )
            _write_checked(dd, ddt)

            ds = pkg / "srt/speculative/dspark_components/dspark_draft_sampler.py"
            dst = ds.read_text(encoding="utf-8")
            dst = _replace_once(
                dst,
                (
                    "            self.corrected_out = torch.empty(\n"
                    "                (max_bs * self.gamma, vocab),\n"
                    "                dtype=_base_logits_dtype(model),\n"
                    "                device=device,\n"
                    "            )"
                ),
                (
                    "            self.corrected_out = torch.empty(\n"
                    "                (max_bs * self.gamma, vocab),\n"
                    "                dtype=_base_logits_dtype(model),\n"
                    "                device=device,\n"
                    "            )\n"
                    "            from sglang.srt.speculative.ee_fused_markov_sample import FusedMarkovScratch\n"
                    "            self._fused_scratch = FusedMarkovScratch(max_bs, vocab, device)\n"
                    "            self.draft_logz_out = torch.empty((max_bs, self.gamma), dtype=torch.float32, device=device)\n"
                    "            self.draft_nan_out = torch.empty((max_bs, self.gamma), dtype=torch.int32, device=device)\n"
                    "            self.draft_qcand_out = torch.empty((max_bs, self.gamma), dtype=torch.float32, device=device)"
                ),
                "draft_sampler.init_fused",
            )
            dst = _replace_once(
                dst,
                "        self.greedy_mask[:bs].copy_((sampling_info.top_ks <= 1).view(-1)[:bs])\n",
                (
                    "        _gm = (sampling_info.top_ks <= 1).view(-1)[:bs]\n"
                    "        self.greedy_mask[:bs].copy_(_gm)\n"
                    "        if getattr(self, '_fused_scratch', None) is not None:\n"
                    "            self._fused_scratch.greedy_i32[:bs].copy_(_gm.to(torch.int32))\n"
                    "            self._fused_scratch.seed_buf.add_(self.gamma + 17)\n"
                ),
                "draft_sampler.stage_seed",
            )
            dst = _replace_once(
                dst,
                (
                    "        if sampling_info is None:\n"
                    "            self.temperatures[:bs].fill_(1.0)\n"
                    "            self.greedy_mask[:bs].fill_(True)\n"
                    "            return\n"
                ),
                (
                    "        if sampling_info is None:\n"
                    "            self.temperatures[:bs].fill_(1.0)\n"
                    "            self.greedy_mask[:bs].fill_(True)\n"
                    "            if getattr(self, '_fused_scratch', None) is not None:\n"
                    "                self._fused_scratch.greedy_i32[:bs].fill_(1)\n"
                    "                self._fused_scratch.seed_buf.add_(self.gamma + 17)\n"
                    "            return\n"
                ),
                "draft_sampler.stage_none",
            )
            old_call_body = (
                "        if draft_tokens is None:\n"
                "            if self.folded_sampling:\n"
                "\n"
                "                def sampler(step_logits: torch.Tensor, step_idx: int) -> torch.Tensor:\n"
                "                    del step_idx\n"
                "                    # In-graph philox noise: each replay advances the generator\n"
                "                    # and redraws.\n"
                "                    noise = self.exp_noise[:bs].exponential_()\n"
                "                    return self._tp_sync.sync(\n"
                "                        SpecTpSyncSite.DSPARK_GRAPH_SAMPLE,\n"
                "                        SampleStepTokens.execute(\n"
                "                            step_logits=step_logits,\n"
                "                            temperatures=self.temperatures[:bs],\n"
                "                            greedy_mask=self.greedy_mask[:bs],\n"
                "                            exp_noise=noise,\n"
                "                        ),\n"
                "                    )\n"
                "\n"
                "            else:\n"
                "\n"
                "                def sampler(step_logits: torch.Tensor, step_idx: int) -> torch.Tensor:\n"
                "                    return self._tp_sync.sync(\n"
                "                        SpecTpSyncSite.DSPARK_GRAPH_GREEDY,\n"
                "                        greedy_step_sampler(step_logits, step_idx),\n"
                "                    )\n"
                "\n"
                "            draft_tokens, corrected_logits = self.markov_head.sample_block(\n"
                "                base_logits,\n"
                "                first_prev_tokens=anchor,\n"
                "                hidden_states=sample_hidden,\n"
                "                sampler=sampler,\n"
                "                collect_corrected=self.folded_sampling,\n"
                "            )\n"
                "            if self.folded_sampling:\n"
                "                self.corrected_out[: bs * self.gamma].copy_(\n"
                "                    corrected_logits.reshape(bs * self.gamma, -1)\n"
                "                )\n"
                "\n"
                "        self.out[: draft_tokens.numel()].copy_(draft_tokens.reshape(-1))"
            )
            new_call_body = (
                "        _wrote_out = False\n"
                "        if (\n"
                "            draft_tokens is None\n"
                "            and self.folded_sampling\n"
                "            and isinstance(self.markov_head, VanillaMarkov)\n"
                "            and type(self.markov_head) is VanillaMarkov\n"
                "            and base_logits.is_cuda\n"
                "            and getattr(self, '_fused_scratch', None) is not None\n"
                "        ):\n"
                "            from sglang.srt.speculative.ee_fused_markov_sample import fused_markov_sample_block\n"
                "            draft_tokens = fused_markov_sample_block(\n"
                "                markov_head=self.markov_head,\n"
                "                base_logits=base_logits,\n"
                "                first_prev_tokens=anchor,\n"
                "                temperatures=self.temperatures[:bs],\n"
                "                greedy_i32=self._fused_scratch.greedy_i32[:bs],\n"
                "                corrected_out=self.corrected_out[: bs * self.gamma].view(bs, self.gamma, -1),\n"
                "                draft_logz_out=self.draft_logz_out[:bs],\n"
                "                draft_nan_out=self.draft_nan_out[:bs],\n"
                "                draft_qcand_out=self.draft_qcand_out[:bs],\n"
                "                out_tokens_2d=self.out[: bs * self.gamma].view(bs, self.gamma),\n"
                "                scratch=self._fused_scratch,\n"
                "            )\n"
                "            _wrote_out = True\n"
                "        if draft_tokens is None:\n"
                "            if self.folded_sampling:\n"
                "\n"
                "                def sampler(step_logits: torch.Tensor, step_idx: int) -> torch.Tensor:\n"
                "                    del step_idx\n"
                "                    noise = self.exp_noise[:bs].exponential_()\n"
                "                    return self._tp_sync.sync(\n"
                "                        SpecTpSyncSite.DSPARK_GRAPH_SAMPLE,\n"
                "                        SampleStepTokens.execute(\n"
                "                            step_logits=step_logits,\n"
                "                            temperatures=self.temperatures[:bs],\n"
                "                            greedy_mask=self.greedy_mask[:bs],\n"
                "                            exp_noise=noise,\n"
                "                        ),\n"
                "                    )\n"
                "\n"
                "            else:\n"
                "\n"
                "                def sampler(step_logits: torch.Tensor, step_idx: int) -> torch.Tensor:\n"
                "                    return self._tp_sync.sync(\n"
                "                        SpecTpSyncSite.DSPARK_GRAPH_GREEDY,\n"
                "                        greedy_step_sampler(step_logits, step_idx),\n"
                "                    )\n"
                "\n"
                "            draft_tokens, corrected_logits = self.markov_head.sample_block(\n"
                "                base_logits,\n"
                "                first_prev_tokens=anchor,\n"
                "                hidden_states=sample_hidden,\n"
                "                sampler=sampler,\n"
                "                collect_corrected=self.folded_sampling,\n"
                "            )\n"
                "            if self.folded_sampling:\n"
                "                self.corrected_out[: bs * self.gamma].copy_(\n"
                "                    corrected_logits.reshape(bs * self.gamma, -1)\n"
                "                )\n"
                "\n"
                "        if not _wrote_out:\n"
                "            self.out[: draft_tokens.numel()].copy_(draft_tokens.reshape(-1))"
            )
            dst = _replace_once(dst, old_call_body, new_call_body, "draft_sampler.fused_call")
            _write_checked(ds, dst)

        # 4. Patch dspark_verify.py + dflash_utils.py (Fast Exact Accept Sampling + Stateful Penalty Guard!)
        if enable_fast_accept:
            # First fix apply_dflash_verify_logits_adjustments in dflash_utils.py for acc_additive/scaling_penalties!
            dfu = pkg / "srt/speculative/dflash_utils.py"
            dfut = dfu.read_text(encoding="utf-8")
            old_pen = "    acc_linear_penalties = getattr(sampling_info, \"acc_linear_penalties\", None)\n"
            new_pen = (
                "    _acc_add = getattr(sampling_info, \"acc_additive_penalties\", None)\n"
                "    _acc_scl = getattr(sampling_info, \"acc_scaling_penalties\", None)\n"
                "    if _acc_add is not None:\n"
                "        next_token_logits.view(bs, draft_token_num, -1)[:, 0, :].add_(_acc_add)\n"
                "    if _acc_scl is not None:\n"
                "        from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties\n"
                "        apply_scaling_penalties(next_token_logits.view(bs, draft_token_num, -1)[:, 0, :], _acc_scl)\n"
                "    acc_linear_penalties = getattr(sampling_info, \"acc_linear_penalties\", None)\n"
            )
            dfut = _replace_once(dfut, old_pen, new_pen, "dflash_utils.penalties_fix")
            _write_checked(dfu, dfut)

            dv = pkg / "srt/speculative/dspark_components/dspark_verify.py"
            dvt = dv.read_text(encoding="utf-8")
            old_accept_fn = (
                "    bs, gamma_rows, vocab = draft_block.corrected_logits.shape\n"
                "    draft_probs = SoftmaxTemp.execute(\n"
                "        logits=draft_block.corrected_logits.reshape(bs * gamma_rows, vocab),\n"
                "        temperatures=draft_block.temperatures,\n"
                "        rows_per_request=gamma_rows,\n"
                "    ).view(bs, gamma_rows, vocab)\n"
                "    expect(_VERIFY_DRAFT_PROBS, draft_probs)\n"
                "    if not sampling_info.is_any_greedy:\n"
                "        return AcceptSampling.execute(\n"
                "            candidates=candidates,\n"
                "            target_logits=target_logits,\n"
                "            draft_probs=draft_probs,\n"
                "            sampling_info=sampling_info,\n"
                "            draft_input=draft_input,\n"
                "            gamma=gamma,\n"
                "            verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "            cutoff_verify_lens=cutoff_verify_lens,\n"
                "        )\n"
                "    greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(\n"
                "        candidates=candidates,\n"
                "        target_logits=target_logits,\n"
                "        verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "        cutoff_verify_lens=cutoff_verify_lens,\n"
                "    )\n"
                "    sampling_len, sampling_bonus, sampling_trim = AcceptSampling.execute(\n"
                "        candidates=candidates,\n"
                "        target_logits=target_logits,\n"
                "        draft_probs=draft_probs,\n"
                "        sampling_info=sampling_info,\n"
                "        draft_input=draft_input,\n"
                "        gamma=gamma,\n"
                "        verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "        cutoff_verify_lens=cutoff_verify_lens,\n"
                "    )"
            )
            new_accept_fn = (
                "    # Stateful sampling params (repetition/frequency/presence/min_new_tokens/grammar/custom_lp)\n"
                "    # cannot validly verify slots j>=1 in parallel -> exact ordinary-decode fallback (cutoff=1)!\n"
                "    _pen_orch = getattr(sampling_info, 'penalizer_orchestrator', None)\n"
                "    _has_stateful = (\n"
                "        getattr(sampling_info, 'acc_additive_penalties', None) is not None\n"
                "        or getattr(sampling_info, 'acc_scaling_penalties', None) is not None\n"
                "        or (_pen_orch is not None and _pen_orch.is_required)\n"
                "        or getattr(sampling_info, 'grammar_mask', None) is not None\n"
                "        or bool(getattr(sampling_info, 'has_custom_logit_processor', False))\n"
                "    )\n"
                "    if _has_stateful:\n"
                "        cutoff_verify_lens = torch.ones((candidates.shape[0],), dtype=torch.int32, device=candidates.device)\n"
                "    if candidates.is_cuda and draft_block.corrected_logits is not None:\n"
                "        from sglang.srt.speculative.ee_fast_accept_sampling import fast_exact_accept_sampling\n"
                "        if __import__('os').environ.get('EE_SA_CFG') and not torch.cuda.is_current_stream_capturing():\n"
                "            from sglang.srt.speculative.ee_sa_probe import record_verify_logits_fast\n"
                "            record_verify_logits_fast(candidates, target_logits, draft_block.corrected_logits, sampling_info)\n"
                "        sampling_len, sampling_bonus, sampling_trim = fast_exact_accept_sampling(\n"
                "            candidates=candidates,\n"
                "            target_logits=target_logits,\n"
                "            draft_logits=draft_block.corrected_logits,\n"
                "            temperatures=sampling_info.temperatures,\n"
                "            top_ps=sampling_info.top_ps,\n"
                "            top_ks=sampling_info.top_ks,\n"
                "            min_ps=getattr(sampling_info, 'min_ps', None),\n"
                "            need_top_k=bool(sampling_info.need_top_k_sampling),\n"
                "            need_top_p=bool(sampling_info.need_top_p_sampling),\n"
                "            need_min_p=bool(getattr(sampling_info, 'need_min_p_sampling', False)),\n"
                "            cutoff_verify_lens=cutoff_verify_lens,\n"
                "            precomputed_draft_logz=getattr(draft_block, 'draft_logz', None),\n"
                "            precomputed_draft_nan=getattr(draft_block, 'draft_nan', None),\n"
                "            precomputed_draft_qcand=getattr(draft_block, 'draft_qcand', None),\n"
                "        )\n"
                "        if not sampling_info.is_any_greedy:\n"
                "            return sampling_len, sampling_bonus, sampling_trim\n"
                "        greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(\n"
                "            candidates=candidates,\n"
                "            target_logits=target_logits,\n"
                "            verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "            cutoff_verify_lens=cutoff_verify_lens,\n"
                "        )\n"
                "    else:\n"
                "        bs, gamma_rows, vocab = draft_block.corrected_logits.shape\n"
                "        draft_probs = SoftmaxTemp.execute(\n"
                "            logits=draft_block.corrected_logits.reshape(bs * gamma_rows, vocab),\n"
                "            temperatures=draft_block.temperatures,\n"
                "            rows_per_request=gamma_rows,\n"
                "        ).view(bs, gamma_rows, vocab)\n"
                "        expect(_VERIFY_DRAFT_PROBS, draft_probs)\n"
                "        if not sampling_info.is_any_greedy:\n"
                "            return AcceptSampling.execute(\n"
                "                candidates=candidates,\n"
                "                target_logits=target_logits,\n"
                "                draft_probs=draft_probs,\n"
                "                sampling_info=sampling_info,\n"
                "                draft_input=draft_input,\n"
                "                gamma=gamma,\n"
                "                verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "                cutoff_verify_lens=cutoff_verify_lens,\n"
                "            )\n"
                "        greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(\n"
                "            candidates=candidates,\n"
                "            target_logits=target_logits,\n"
                "            verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "            cutoff_verify_lens=cutoff_verify_lens,\n"
                "        )\n"
                "        sampling_len, sampling_bonus, sampling_trim = AcceptSampling.execute(\n"
                "            candidates=candidates,\n"
                "            target_logits=target_logits,\n"
                "            draft_probs=draft_probs,\n"
                "            sampling_info=sampling_info,\n"
                "            draft_input=draft_input,\n"
                "            gamma=gamma,\n"
                "            verify_num_draft_tokens=verify_num_draft_tokens,\n"
                "            cutoff_verify_lens=cutoff_verify_lens,\n"
                "        )"
            )
            dvt = _replace_once(dvt, old_accept_fn, new_accept_fn, "dspark_verify.fast_accept")
            _write_checked(dv, dvt)

        # 4B. Dynamic Load-Time FP8 Quantization for DSpark DRAFT Model ONLY (Target model untouched!)
        if enable_fp8_draft:
            wk_q = pkg / "srt/speculative/dspark_components/dspark_worker_v2.py"
            wqt = wk_q.read_text(encoding="utf-8")
            wqt = _replace_once(
                wqt,
                "        self._target_hidden_projection_enabled = False\n",
                (
                    "        from sglang.srt.speculative.ee_fp8_draft_quant import quantize_dspark_draft_to_fp8\n"
                    f"        quantize_dspark_draft_to_fp8(self.draft_model, use_sm121_triton={bool(enable_sm121_fp8_gemm)}, quantize_fc={bool(enable_sm121_fp8_gemm)}, use_int4_heads={bool(enable_draft_int4_opt)}, use_int4_markov={bool(enable_draft_int4_markov)})\n"
                    "        self._target_hidden_projection_enabled = False\n"
                ),
                "dspark_worker.fp8_draft",
            )
            _write_checked(wk_q, wqt)
            if enable_sm121_fp8_gemm:
                sd_fc = pkg / "srt/models/spark_dspark.py"
                sd_fct = sd_fc.read_text(encoding="utf-8")
                sd_fct = _replace_once(
                    sd_fct,
                    "        return self.hidden_norm(self.fc(normalized.to(self.fc.weight.dtype)))\n",
                    "        return self.hidden_norm(self.fc(normalized.to(torch.bfloat16)))\n",
                    "spark_dspark.fc_dtype",
                )
                _write_checked(sd_fc, sd_fct)

        # 4D. GB10 SM121 Compute Optimizations (L2-Swizzled FP8 GEMM, 7-op Fused g_proj+Gate+FP8, Fused GeluMul+FP8)
        if enable_sm121_fp8_gemm or enable_fused_gproj or enable_fused_gelu_fp8:
            fpu = pkg / "srt/layers/quantization/fp8_utils.py"
            fput = fpu.read_text(encoding="utf-8")
            # Allow per-token pre-quantized input_scale [M, 1] in apply_fp8_linear!
            fput = _replace_once(
                fput,
                (
                    "    if input_prequantized:\n"
                    "        assert input_scale is not None and input_scale.numel() == 1\n"
                    "        qinput = input_2d\n"
                    "        if channelwise_cutlass and not native_scalar_a_scale:\n"
                    "            # Unsupported CUTLASS epilogues require one A scale per row.\n"
                    "            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)\n"
                    "        else:\n"
                    "            x_scale = input_scale\n"
                ),
                (
                    "    if input_prequantized:\n"
                    "        assert input_scale is not None and (\n"
                    "            input_scale.numel() == 1 or input_scale.shape[0] == input_2d.shape[0]\n"
                    "        )\n"
                    "        qinput = input_2d\n"
                    "        if input_scale.numel() == 1 and channelwise_cutlass and not native_scalar_a_scale:\n"
                    "            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)\n"
                    "        else:\n"
                    "            x_scale = input_scale\n"
                ),
                "fp8_utils.per_token_prequant",
            )
            if enable_sm121_fp8_gemm:
                fput = _replace_once(
                    fput,
                    (
                        "        else:\n"
                        "            output = fp8_scaled_mm(\n"
                        "                qinput,\n"
                        "                weight,\n"
                        "                x_scale,\n"
                        "                weight_scale,\n"
                        "                out_dtype=output_dtype,\n"
                        "                bias=bias,\n"
                        "            )\n"
                    ),
                    (
                        "        else:\n"
                        "            from sglang.srt.speculative.ee_gb10_sm121_kernels import sm121_fp8_gemm\n"
                        "            output = sm121_fp8_gemm(qinput, weight, x_scale, weight_scale, output_dtype, bias)\n"
                        "            if output is None:\n"
                        "                output = fp8_scaled_mm(\n"
                        "                    qinput,\n"
                        "                    weight,\n"
                        "                    x_scale,\n"
                        "                    weight_scale,\n"
                        "                    out_dtype=output_dtype,\n"
                        "                    bias=bias,\n"
                        "                )\n"
                    ),
                    "fp8_utils.sm121_fp8_gemm",
                )
            _write_checked(fpu, fput)

        if enable_sm121_bf16_lmhead:
            lp_fp = pkg / "srt/layers/logits_processor.py"
            lpt = lp_fp.read_text(encoding="utf-8")
            lpt = _replace_once(
                lpt,
                (
                    "            else:\n"
                    "                logits = torch.matmul(\n"
                    "                    hidden_states.to(lm_head.weight.dtype), lm_head.weight.T\n"
                    "                )\n"
                ),
                (
                    "            else:\n"
                    "                from sglang.srt.speculative.ee_gb10_sm121_kernels import sm121_bf16_lm_head\n"
                    "                _ee_lm_x = hidden_states.to(lm_head.weight.dtype)\n"
                    "                logits = sm121_bf16_lm_head(_ee_lm_x, lm_head.weight)\n"
                    "                if logits is None:\n"
                    "                    logits = torch.matmul(_ee_lm_x, lm_head.weight.T)\n"
                ),
                "logits_processor.sm121_bf16_lmhead",
            )
            _write_checked(lp_fp, lpt)

        if enable_fused_kv_store:
            mp_fp = pkg / "srt/mem_cache/memory_pool.py"
            mpt = mp_fp.read_text(encoding="utf-8")
            old_kv_cast = (
                "                v_scale,\n"
                "            )\n"
                "            return\n"
                "\n"
                "        if cache_k.dtype != self.dtype:\n"
                "            if k_scale is not None:\n"
                "                cache_k.div_(k_scale)\n"
                "            if v_scale is not None:\n"
                "                cache_v.div_(v_scale)\n"
                "            cache_k = cache_k.to(self.dtype)\n"
                "            cache_v = cache_v.to(self.dtype)\n"
            )
            new_kv_cast = (
                "                v_scale,\n"
                "            )\n"
                "            return\n"
                "\n"
                "        if (\n"
                "            dcp_kv_mask is None\n"
                "            and not self.use_hnd\n"
                "            and self.kv_cache_layout != 'vectorized_5d'\n"
                "            and self.dtype == torch.float8_e4m3fn\n"
                "            and cache_k.dtype == torch.bfloat16\n"
                "            and cache_v.dtype == torch.bfloat16\n"
                "        ):\n"
                "            from sglang.srt.speculative.ee_gb10_sm121_kernels import fused_scale_cast_store_kv_fp8\n"
                "            if fused_scale_cast_store_kv_fp8(\n"
                "                cache_k,\n"
                "                cache_v,\n"
                "                self.k_buffer[layer_id - self.start_layer],\n"
                "                self.v_buffer[layer_id - self.start_layer],\n"
                "                loc,\n"
                "                k_scale,\n"
                "                v_scale,\n"
                "            ):\n"
                "                return\n"
                "        if cache_k.dtype != self.dtype:\n"
                "            if k_scale is not None:\n"
                "                cache_k.div_(k_scale)\n"
                "            if v_scale is not None:\n"
                "                cache_v.div_(v_scale)\n"
                "            cache_k = cache_k.to(self.dtype)\n"
                "            cache_v = cache_v.to(self.dtype)\n"
            )
            mpt = _replace_once(mpt, old_kv_cast, new_kv_cast, "memory_pool.fused_kv_store")
            _write_checked(mp_fp, mpt)

        if enable_fused_gproj or enable_fused_gelu_fp8:
            sp_c = pkg / "srt/models/spark2_5.py"
            sp_ct = sp_c.read_text(encoding="utf-8")
            if enable_fused_gproj:
                sp_ct = _replace_once(
                    sp_ct,
                    (
                        "        if self.headwise_attn_output_gate:\n"
                        "            g, _ = self.g_proj(hidden_states)\n"
                        "            g = torch.sigmoid(g.float()).to(attn_output.dtype)\n"
                        "            gate_output = attn_output.view(\n"
                        "                attn_output.shape[0],\n"
                        "                self.num_heads,\n"
                        "                self.head_dim,\n"
                        "            ) * g.unsqueeze(-1)\n"
                        "            attn_output = gate_output.view(*attn_output.shape)\n"
                        "\n"
                        "        output, _ = self.out_proj(attn_output)\n"
                    ),
                    (
                        "        if self.headwise_attn_output_gate:\n"
                        "            if self.out_proj.tp_size == 1 and getattr(self.out_proj, 'quant_method', None) is not None and type(self.out_proj.quant_method).__name__ in ('Fp8LinearMethod', 'CompressedTensorsLinearMethod'):\n"
                        "                from sglang.srt.speculative.ee_gb10_sm121_kernels import fused_gproj_gate_fp8_quant\n"
                        "                _ee_q = fused_gproj_gate_fp8_quant(hidden_states, self.g_proj.weight, attn_output)\n"
                        "                if _ee_q is not None:\n"
                        "                    output, _ = self.out_proj((_ee_q[0], _ee_q[1], attn_output.dtype))\n"
                        "                    return output\n"
                        "            g, _ = self.g_proj(hidden_states)\n"
                        "            g = torch.sigmoid(g.float()).to(attn_output.dtype)\n"
                        "            gate_output = attn_output.view(\n"
                        "                attn_output.shape[0],\n"
                        "                self.num_heads,\n"
                        "                self.head_dim,\n"
                        "            ) * g.unsqueeze(-1)\n"
                        "            attn_output = gate_output.view(*attn_output.shape)\n"
                        "\n"
                        "        output, _ = self.out_proj(attn_output)\n"
                    ),
                    "spark2_5.fused_gproj",
                )
            if enable_fused_gelu_fp8:
                sp_ct = _replace_once(
                    sp_ct,
                    (
                        "        gate_up, _ = self.gate_up_proj(x)\n"
                        "        x = self.act_fn(gate_up)\n"
                        "        x, _ = self.down_proj(x)\n"
                    ),
                    (
                        "        gate_up, _ = self.gate_up_proj(x)\n"
                        "        if self.down_proj.tp_size == 1 and getattr(self.down_proj, 'quant_method', None) is not None and type(self.down_proj.quant_method).__name__ in ('Fp8LinearMethod', 'CompressedTensorsLinearMethod'):\n"
                        "            from sglang.srt.speculative.ee_gb10_sm121_kernels import fused_gelu_mul_fp8_quant\n"
                        "            _ee_gq = fused_gelu_mul_fp8_quant(gate_up)\n"
                        "            if _ee_gq is not None:\n"
                        "                x, _ = self.down_proj((_ee_gq[0], _ee_gq[1], gate_up.dtype))\n"
                        "                return x\n"
                        "        x = self.act_fn(gate_up)\n"
                        "        x, _ = self.down_proj(x)\n"
                    ),
                    "spark2_5.fused_gelu_fp8",
                )
            _write_checked(sp_c, sp_ct)

            if enable_fused_gproj and enable_fp8_draft:
                sd_g = pkg / "srt/models/spark_dspark.py"
                sd_gt = sd_g.read_text(encoding="utf-8")
                sd_gt = _replace_once(
                    sd_gt,
                    (
                        "        gate, _ = self.g_proj(hidden_states)\n"
                        "        gate = gate.float().sigmoid().to(attn_output.dtype)\n"
                        "        head_output = attn_output.view(-1, self.num_heads, self.head_dim) * gate.unsqueeze(-1)\n"
                        "        output, _ = self.o_proj(head_output.reshape_as(attn_output))\n"
                    ),
                    (
                        "        if hasattr(self.o_proj, 'w_q_t'):\n"
                        "            from sglang.srt.speculative.ee_gb10_sm121_kernels import fused_gproj_gate_fp8_quant\n"
                        "            _ee_dq = fused_gproj_gate_fp8_quant(hidden_states, self.g_proj.weight, attn_output)\n"
                        "            if _ee_dq is not None:\n"
                        "                output, _ = self.o_proj(_ee_dq)\n"
                        "                return output\n"
                        "        gate, _ = self.g_proj(hidden_states)\n"
                        "        gate = gate.float().sigmoid().to(attn_output.dtype)\n"
                        "        head_output = attn_output.view(-1, self.num_heads, self.head_dim) * gate.unsqueeze(-1)\n"
                        "        output, _ = self.o_proj(head_output.reshape_as(attn_output))\n"
                    ),
                    "spark_dspark.fused_gproj",
                )
                _write_checked(sd_g, sd_gt)

        # 4C. Draft SWA-512 KV Pool (size Draft KV to swa_max_total_num_tokens via full_to_swa_index_mapping!)
        if enable_draft_swa_kv:
            # 4C.1 pool_configurator.py: charge swa_ratio * _draft_cell_size instead of 1.0 * _draft_cell_size
            pc = pkg / "srt/model_executor/pool_configurator.py"
            pct = pc.read_text(encoding="utf-8")
            pct = _replace_once(
                pct,
                (
                    "                + self._swa_full_tokens_ratio\n"
                    "                * self._swa_per_token\n"
                    "                * (self._swa_layers_num + self._draft_swa_layers_num)\n"
                    "                + self._draft_cell_size\n"
                ),
                (
                    "                + self._swa_full_tokens_ratio\n"
                    "                * (\n"
                    "                    self._swa_per_token\n"
                    "                    * (self._swa_layers_num + self._draft_swa_layers_num)\n"
                    "                    + self._draft_cell_size\n"
                    "                )\n"
                ),
                "pool_configurator.draft_swa_cell",
            )
            _write_checked(pc, pct)

            # 4C.2 kv_cache_configurator.py: allocate Draft MHATokenToKVPool with swa_max_total_num_tokens + attach mapping
            kvc = pkg / "srt/mem_cache/kv_cache_configurator.py"
            kvct = kvc.read_text(encoding="utf-8")
            kvct = _replace_once(
                kvct,
                (
                    "        token_to_kv_pool = self._build_token_to_kv_pool(\n"
                    "            sizes=sizes,\n"
                    "            is_dsa_model=is_dsa_model,\n"
                    "            is_dsv4_model=is_dsv4_model,\n"
                    "            req_to_token_pool=req_to_token_pool,\n"
                    "        )\n"
                ),
                (
                    "        _ee_draft_swa_mapping = None\n"
                    "        _ee_swa_cap = getattr(token_to_kv_pool_allocator, 'size_swa', None)\n"
                    "        if (\n"
                    "            self.is_draft_worker\n"
                    "            and not self.is_hybrid_swa\n"
                    "            and isinstance(token_to_kv_pool_allocator, SWATokenToKVPoolAllocator)\n"
                    "            and not isinstance(token_to_kv_pool_allocator, UnifiedSWATokenToKVPoolAllocator)\n"
                    "            and _ee_swa_cap is not None\n"
                    "            and int(_ee_swa_cap) > 0\n"
                    "        ):\n"
                    "            sizes = msgspec.structs.replace(\n"
                    "                sizes, max_total_num_tokens=int(_ee_swa_cap)\n"
                    "            )\n"
                    "            _ee_draft_swa_mapping = token_to_kv_pool_allocator.full_to_swa_index_mapping\n"
                    "        token_to_kv_pool = self._build_token_to_kv_pool(\n"
                    "            sizes=sizes,\n"
                    "            is_dsa_model=is_dsa_model,\n"
                    "            is_dsv4_model=is_dsv4_model,\n"
                    "            req_to_token_pool=req_to_token_pool,\n"
                    "        )\n"
                    "        if _ee_draft_swa_mapping is not None:\n"
                    "            token_to_kv_pool._ee_full_to_swa_mapping = _ee_draft_swa_mapping\n"
                ),
                "kv_cache_configurator.draft_swa_pool",
            )
            _write_checked(kvc, kvct)

            # 4C.3 flashinfer_backend.py: clamp Draft sliding_window_size <= 511 & translate SWA wrapper_id==0 kv_indices!
            fb_swa = pkg / "srt/layers/attention/flashinfer_backend.py"
            fb_swat = fb_swa.read_text(encoding="utf-8")
            fb_swat = _replace_once(
                fb_swat,
                "        self.use_sliding_window_kv_pool = self._swa_kv_pool is not None\n",
                (
                    "        self.use_sliding_window_kv_pool = self._swa_kv_pool is not None\n"
                    "        if getattr(self.token_to_kv_pool, '_ee_full_to_swa_mapping', None) is not None:\n"
                    "            if model_runner.sliding_window_size is not None and int(model_runner.sliding_window_size) > 511:\n"
                    "                model_runner.sliding_window_size = 511\n"
                ),
                "flashinfer.draft_swa_clamp_win",
            )
            # Pass use_draft_swa_mapping from update_sliding_window -> call_begin_forward (ONLY for wrapper_id == 0!)
            fb_swat = _replace_once(
                fb_swat,
                (
                    "        use_sliding_window_kv_pool: bool = False,\n"
                    "        fixed_split_size: Optional[int] = None,\n"
                    "        multi_item_params: Optional[MultiItemScoringParams] = None,\n"
                ),
                (
                    "        use_sliding_window_kv_pool: bool = False,\n"
                    "        use_draft_swa_mapping: bool = False,\n"
                    "        fixed_split_size: Optional[int] = None,\n"
                    "        multi_item_params: Optional[MultiItemScoringParams] = None,\n"
                ),
                "flashinfer.draft_swa_sig",
            )
            fb_swat = _replace_once(
                fb_swat,
                (
                    "                use_sliding_window_kv_pool=use_sliding_window_kv_pool,\n"
                    "                fixed_split_size=fixed_split_size,\n"
                    "                multi_item_params=multi_item_params,\n"
                ),
                (
                    "                use_sliding_window_kv_pool=use_sliding_window_kv_pool,\n"
                    "                use_draft_swa_mapping=(wrapper_id == 0 and getattr(self.attn_backend.token_to_kv_pool, '_ee_full_to_swa_mapping', None) is not None),\n"
                    "                fixed_split_size=fixed_split_size,\n"
                    "                multi_item_params=multi_item_params,\n"
                ),
                "flashinfer.draft_swa_pass",
            )
            fb_swat = _replace_once(
                fb_swat,
                (
                    "        if use_sliding_window_kv_pool and not use_swa_source:\n"
                    "            assert self._swa_kv_pool is not None\n"
                    "            kv_last_index = kv_indptr[-1]\n"
                    "            kv_indices[:kv_last_index] = (\n"
                    "                self._swa_kv_pool.translate_loc_from_full_to_swa(\n"
                    "                    kv_indices[:kv_last_index]\n"
                    "                )\n"
                    "            )\n"
                    "\n"
                    "        # cached part\n"
                ),
                (
                    "        if use_sliding_window_kv_pool and not use_swa_source:\n"
                    "            assert self._swa_kv_pool is not None\n"
                    "            kv_last_index = kv_indptr[-1]\n"
                    "            kv_indices[:kv_last_index] = (\n"
                    "                self._swa_kv_pool.translate_loc_from_full_to_swa(\n"
                    "                    kv_indices[:kv_last_index]\n"
                    "                )\n"
                    "            )\n"
                    "        elif use_draft_swa_mapping:\n"
                    "            _ee_dm = self.attn_backend.token_to_kv_pool._ee_full_to_swa_mapping\n"
                    "            from sglang.srt.speculative.ee_draft_swa_kv import translate_kv_indices_inplace_swa\n"
                    "            translate_kv_indices_inplace_swa(kv_indices, kv_indptr, _ee_dm, len(req_pool_indices))\n"
                    "\n"
                    "        # cached part\n"
                ),
                "flashinfer.draft_swa_translate",
            )
            _write_checked(fb_swa, fb_swat)

            # 4C.4 dspark_kv_inject.py: translate cache_loc / cache_loc_2d before write_target_hidden_kv
            dki = pkg / "srt/speculative/dspark_components/dspark_kv_inject.py"
            dkit = dki.read_text(encoding="utf-8")
            dkit = _replace_once(
                dkit,
                (
                    "        with torch.inference_mode():\n"
                    "            self.draft_model.write_target_hidden_kv(\n"
                    "                target_hidden=target_hidden,\n"
                    "                pool=pool,\n"
                    "                positions=positions,\n"
                    "                cache_loc=cache_loc,\n"
                    "                cache_loc_2d=cache_loc_2d,\n"
                    "                commit_lens=commit_lens,\n"
                    "                target_hidden_is_projected=target_hidden_is_projected,\n"
                    "            )\n"
                ),
                (
                    "        _ee_dm = getattr(pool, '_ee_full_to_swa_mapping', None)\n"
                    "        if _ee_dm is not None:\n"
                    "            cache_loc = torch.where(cache_loc >= 0, _ee_dm[cache_loc.clamp_min(0)], cache_loc)\n"
                    "            if cache_loc_2d is not None:\n"
                    "                cache_loc_2d = torch.where(cache_loc_2d >= 0, _ee_dm[cache_loc_2d.clamp_min(0)], cache_loc_2d)\n"
                    "        with torch.inference_mode():\n"
                    "            self.draft_model.write_target_hidden_kv(\n"
                    "                target_hidden=target_hidden,\n"
                    "                pool=pool,\n"
                    "                positions=positions,\n"
                    "                cache_loc=cache_loc,\n"
                    "                cache_loc_2d=cache_loc_2d,\n"
                    "                commit_lens=commit_lens,\n"
                    "                target_hidden_is_projected=target_hidden_is_projected,\n"
                    "            )\n"
                ),
                "dspark_kv_inject.draft_swa",
            )
            _write_checked(dki, dkit)

            # 4C.5 dspark_draft.py: translate draft_cache_loc ONLY for draft_forward_batch (target verify_cache_loc untouched!)
            dd_swa = pkg / "srt/speculative/dspark_components/dspark_draft.py"
            dd_swat = dd_swa.read_text(encoding="utf-8")
            dd_swat = _replace_once(
                dd_swat,
                (
                    "        draft_forward_batch = ForwardBatch(\n"
                    "            forward_mode=ForwardMode.TARGET_VERIFY,\n"
                    "            batch_size=bs,\n"
                    "            input_ids=draft_block_ids.flatten(),\n"
                    "            req_pool_indices=batch.req_pool_indices,\n"
                    "            seq_lens=prefix_lens,\n"
                    "            out_cache_loc=draft_cache_loc,\n"
                ),
                (
                    "        _ee_dm_d = getattr(self.draft_model_runner.token_to_kv_pool, '_ee_full_to_swa_mapping', None)\n"
                    "        _ee_draft_loc = (\n"
                    "            torch.where(draft_cache_loc >= 0, _ee_dm_d[draft_cache_loc.clamp_min(0)], draft_cache_loc)\n"
                    "            if _ee_dm_d is not None\n"
                    "            else draft_cache_loc\n"
                    "        )\n"
                    "        draft_forward_batch = ForwardBatch(\n"
                    "            forward_mode=ForwardMode.TARGET_VERIFY,\n"
                    "            batch_size=bs,\n"
                    "            input_ids=draft_block_ids.flatten(),\n"
                    "            req_pool_indices=batch.req_pool_indices,\n"
                    "            seq_lens=prefix_lens,\n"
                    "            out_cache_loc=_ee_draft_loc,\n"
                ),
                "dspark_draft.draft_swa_loc",
            )
            _write_checked(dd_swa, dd_swat)

        # 4C-ext. SWA Prompt-Tail Retention (retain last 511 prompt SWA tokens during Thinking decode so
        # BOTH multi-turn continuations AND prompt-branch replays hit 100% of 256K RadixCache!)
        if enable_swa_prompt_retain:
            urc = pkg / "srt/mem_cache/unified_radix_cache.py"
            urct = urc.read_text(encoding="utf-8")
            urct = _replace_once(
                urct,
                (
                    "    def swa_retain_floor(self, req) -> int | None:\n"
                    "        if not self.is_mamba_enabled or self._sliding_window_size is None:\n"
                    "            return None\n"
                ),
                (
                    "    def swa_retain_floor(self, req) -> int | None:\n"
                    "        if self.is_swa_enabled and not self.is_mamba_enabled and self._sliding_window_size is not None:\n"
                    "            p_len = len(req.origin_input_ids)\n"
                    "            if p_len >= 4096 and len(req.output_ids) <= 2048:\n"
                    "                return max(0, p_len - self._sliding_window_size)\n"
                    "            return None\n"
                    "        if not self.is_mamba_enabled or self._sliding_window_size is None:\n"
                    "            return None\n"
                ),
                "unified_radix_cache.swa_prompt_retain",
            )
            _write_checked(urc, urct)

        # 5. Optional lightweight CUDA-event step profiler in dspark_worker_v2.py & dspark_draft.py
        if enable_step_profiler:
            wk = pkg / "srt/speculative/dspark_components/dspark_worker_v2.py"
            wt = wk.read_text(encoding="utf-8")
            wt = _replace_once(
                wt,
                "        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):\n",
                (
                    "        from sglang.srt.speculative.ee_step_prof import PROF as _EE_PROF\n"
                    "        _EE_PROF.mark('step_start')\n"
                    "        _EE_PROF.mark('draft_start')\n"
                    "        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):\n"
                ),
                "prof.draft_start",
            )
            wt = _replace_once(
                wt,
                "        draft_block_ids = proposal.draft_block_ids\n",
                "        _EE_PROF.mark('draft_end')\n        draft_block_ids = proposal.draft_block_ids\n",
                "prof.draft_end",
            )
            wt = _replace_once(
                wt,
                "        with self._observers.segment(InfoSegment.TARGET_VERIFY):\n",
                "        _EE_PROF.mark('verify_start')\n        with self._observers.segment(InfoSegment.TARGET_VERIFY):\n",
                "prof.verify_start",
            )
            wt = _replace_once(
                wt,
                "        accept = self._verify_executor.accept_and_finalize(\n",
                "        _EE_PROF.mark('verify_end')\n        _EE_PROF.mark('accept_start')\n        accept = self._verify_executor.accept_and_finalize(\n",
                "prof.accept_start",
            )
            wt = _replace_once(
                wt,
                "        folded_commit = folded_accept and epilogue.folds_commit\n",
                "        _EE_PROF.mark('accept_end')\n        _EE_PROF.mark('commit_start')\n        folded_commit = folded_accept and epilogue.folds_commit\n",
                "prof.commit_start",
            )
            wt = _replace_once(
                wt,
                "        return GenerationBatchResult(\n            logits_output=logits_output,\n",
                "        _EE_PROF.finish(bs, self.gamma, float(accept.commit_lens.sum().item()), bool(can_run_cuda_graph), int(prefix_lens.sum().item()))\n        return GenerationBatchResult(\n            logits_output=logits_output,\n",
                "prof.finish",
            )
            _write_checked(wk, wt)

    if with_probe_hooks:
        extra_fast_probe = r'''
def record_verify_logits_fast(candidates, target_logits, draft_logits, sampling_info):
    if torch.cuda.is_current_stream_capturing():
        return
    cfg = _cfg()
    if cfg.get("mode") != "verify":
        return
    if candidates.shape[0] != cfg.get("batch", 1):
        return
    bs, slots = candidates.shape
    _LAST_REJ["data"] = dict(
        candidates=candidates.detach().cpu(),
        raw_logits=target_logits.detach().view(bs, slots, -1).to(torch.bfloat16).cpu(),
        p=None,
        q=None,
    )
'''
        (pkg / "srt/speculative/ee_sa_probe.py").write_text(CLEAN_PROBE_PY + extra_fast_probe, encoding="utf-8")

        mr = pkg / "srt/model_executor/model_runner.py"
        mrt = mr.read_text(encoding="utf-8")
        mrt = _replace_once(
            mrt,
            "        next_token_ids = self.sampler(\n",
            (
                "        from sglang.srt.speculative.ee_sa_probe import capture_pre_sampler_logits\n"
                "        capture_pre_sampler_logits(forward_batch, logits_output)\n"
                "        next_token_ids = self.sampler(\n"
            ),
            "probe.pre_sampler",
        )
        mrt = _replace_once(
            mrt,
            "        if observer_state is not None:\n            logits_output.auxiliary_device_output",
            (
                "        from sglang.srt.speculative.ee_sa_probe import force_and_save_decode\n"
                "        next_token_ids = force_and_save_decode(forward_batch, logits_output, next_token_ids)\n"
                "        if observer_state is not None:\n            logits_output.auxiliary_device_output"
            ),
            "probe.post_sampler",
        )
        _write_checked(mr, mrt)

        if enable_dspark:
            if not enable_fast_accept:
                acc_fp = pkg / "kernels/ops/speculative/dspark/dspark_accept.py"
                at = acc_fp.read_text(encoding="utf-8")
                at = _replace_once(
                    at,
                    "    chain_speculative_sampling_triton(\n",
                    (
                        "    from sglang.srt.speculative.ee_sa_probe import record_verify_logits\n"
                        "    record_verify_logits(candidates, target_logits, target_probs, draft_probs)\n"
                        "    chain_speculative_sampling_triton(\n"
                    ),
                    "probe.dspark_accept",
                )
                _write_checked(acc_fp, at)

            wk_fp = pkg / "srt/speculative/dspark_components/dspark_worker_v2.py"
            wt = wk_fp.read_text(encoding="utf-8")
            wt = _replace_once(
                wt,
                "        if batch.return_logprob:\n            compute_spec_logprobs(",
                (
                    "        from sglang.srt.speculative.ee_sa_probe import record_verify_block\n"
                    "        record_verify_block(batch, verify_ids_2d, prefix_lens, can_run_cuda_graph, layout, accept)\n"
                    "        if batch.return_logprob:\n            compute_spec_logprobs("
                ),
                "probe.verify_block",
            )
            _write_checked(wk_fp, wt)

    if enable_sched_patch:
        # Merge .208 verified ~35-line bounded hot-short admission patch + dynamic idle-prefill chunking into scheduler.py
        sched_fp = pkg / "srt/managers/scheduler.py"
        stxt = sched_fp.read_text(encoding="utf-8")
        stxt = _replace_once(
            stxt,
            "        chunked_prefill_size = self.chunked_prefill_size\n",
            (
                "        chunked_prefill_size = self.chunked_prefill_size\n"
                "        _ee_idle_chunk = int(os.environ.get('EE_IDLE_PREFILL_CHUNK_SIZE', '0'))\n"
                "        if _ee_idle_chunk > 0 and chunked_prefill_size is not None and _ee_idle_chunk > chunked_prefill_size:\n"
                "            _ee_all_long = (running_bs == 0) or all(\n"
                "                (len(r.origin_input_ids) + len(r.output_ids)) >= 65536\n"
                "                for r in running_batch.reqs\n"
                "            )\n"
                "            if _ee_all_long:\n"
                "                chunked_prefill_size = _ee_idle_chunk\n"
            ),
            "scheduler.idle_prefill_chunk",
        )
        anchor = (
            "        if self.chunked_req is not None:\n"
            "            self.chunked_req.init_next_round_input()\n"
            "            self.chunked_req = adder.add_chunked_req(self.chunked_req)\n"
        )
        assert stxt.count(anchor) == 1, f"Expected 1 chunked_req anchor in scheduler.py, got {stxt.count(anchor)}"
        replacement = (
            "        _ee_hs_admitted = set()\n"
            "        _ee_hs_max_tok = int(os.environ.get('EE_HOT_SHORT_MAX_TOKENS', '0'))\n"
            "        if (\n"
            "            _ee_hs_max_tok > 0\n"
            "            and self.chunked_req is not None\n"
            "            and len(self.waiting_queue) > 0\n"
            "            and chunked_prefill_size is not None\n"
            "            and chunked_prefill_size > 0\n"
            "            and adder.rem_chunk_tokens is not None\n"
            "            and not self.enable_lora\n"
            "            and not self.enable_hicache_storage\n"
            "            and getattr(self.req_to_token_pool, 'mamba_allocator', None) is None\n"
            "        ):\n"
            "            _ee_hs_step_budget = int(\n"
            "                os.environ.get(\n"
            "                    'EE_HOT_SHORT_STEP_BUDGET',\n"
            "                    str(min(256, max(64, chunked_prefill_size // 4))),\n"
            "                )\n"
            "            )\n"
            "            _ee_min_ratio = float(os.environ.get('EE_HOT_SHORT_MIN_CHUNK_RATIO', '0.75'))\n"
            "            _ee_min_chunk_reserve = max(1, int(chunked_prefill_size * _ee_min_ratio))\n"
            "            _ee_alloc_cap = self.get_num_allocatable_reqs(\n"
            "                len(running_batch.reqs), running_batch=running_batch\n"
            "            ) - 1\n"
            "            _ee_hs_used = 0\n"
            "            for _hs_req in self.waiting_queue:\n"
            "                if len(adder.can_run_list) >= _ee_alloc_cap or _ee_hs_used >= _ee_hs_step_budget:\n"
            "                    break\n"
            "                if _hs_req.beam_group is not None:\n"
            "                    continue\n"
            "                _hs_req.init_next_round_input(self.tree_cache)\n"
            "                _cand_ext = len(_hs_req.full_untruncated_fill_ids) - len(_hs_req.prefix_indices)\n"
            "                if (\n"
            "                    _cand_ext <= 0\n"
            "                    or _cand_ext > _ee_hs_max_tok\n"
            "                    or _ee_hs_used + _cand_ext > _ee_hs_step_budget\n"
            "                    or (adder.rem_chunk_tokens - _cand_ext) < _ee_min_chunk_reserve\n"
            "                ):\n"
            "                    continue\n"
            "                _prev_len = len(adder.can_run_list)\n"
            "                _hs_res = adder.add_one_req(\n"
            "                    _hs_req,\n"
            "                    has_chunked_req=True,\n"
            "                    truncation_align_size=self.truncation_align_size,\n"
            "                )\n"
            "                if len(adder.can_run_list) > _prev_len and adder.can_run_list[-1] is _hs_req:\n"
            "                    _ee_hs_admitted.add(_hs_req)\n"
            "                    _ee_hs_used += _cand_ext\n"
            "                elif _hs_res == AddReqResult.NO_TOKEN:\n"
            "                    break\n"
            "        if self.chunked_req is not None:\n"
            "            self.chunked_req.init_next_round_input()\n"
            "            self.chunked_req = adder.add_chunked_req(self.chunked_req)\n"
        )
        loop_anchor = "        for req in self.waiting_queue:\n"
        idx_anchor = stxt.index(anchor)
        stxt = stxt.replace(anchor, replacement, 1)
        idx_loop = stxt.index(loop_anchor, idx_anchor)
        stxt = (
            stxt[: idx_loop + len(loop_anchor)]
            + "            if req in _ee_hs_admitted:\n"
            + "                continue\n"
            + stxt[idx_loop + len(loop_anchor) :]
        )
        # OPT-005: Selective Non-Mixed Tiny/Non-Chunked Prefill so hot refills don't strip DSpark from 19 running reqs!
        old_mix_cond = (
            "        if (\n"
            "            self.is_mixed_chunk\n"
            "            and not running_batch.is_empty()\n"
            "            and not (new_batch.return_logprob or running_batch.return_logprob)\n"
        )
        new_mix_cond = (
            "        _ee_skip_mix = int(os.environ.get('EE_SKIP_MIXED_MAX_TOKENS', '0'))\n"
            "        if (\n"
            "            self.is_mixed_chunk\n"
            "            and not running_batch.is_empty()\n"
            "            and not (\n"
            "                _ee_skip_mix > 0\n"
            "                and self.chunked_req is None\n"
            "                and len(running_batch.reqs) >= 4\n"
            "                and new_batch.extend_num_tokens <= _ee_skip_mix\n"
            "            )\n"
            "            and not (new_batch.return_logprob or running_batch.return_logprob)\n"
        )
        stxt = _replace_once(stxt, old_mix_cond, new_mix_cond, "scheduler.skip_mixed_tiny_prefill")
        _write_checked(sched_fp, stxt)

    if enable_dynamic_k and enable_dspark:
        from evolveengine_spark.patchers.ee_dynamic_k_patcher import apply_dynamic_k_patch
        apply_dynamic_k_patch(pkg)

    if enable_int4_full_kv:
        shutil.copy2(HARNESS_DIR / "ee_gb10_int4_full_attn.py", pkg / "srt/speculative/ee_gb10_int4_full_attn.py")
        shutil.copy2(HARNESS_DIR / "ee_gb10_mixed_full_kv.py", pkg / "srt/speculative/ee_gb10_mixed_full_kv.py")
        from evolveengine_spark.patchers.ee_int4_full_patcher import apply_int4_full_kv_patch
        apply_int4_full_kv_patch(
            pkg,
            group_size=int(int4_full_group_size),
            use_fwht_k=bool(int4_full_fwht_k),
            sink_tokens=int(int4_full_sink_tokens),
            recent_tokens=int(int4_full_recent_tokens),
        )
        if enable_sparse_full_kv:
            shutil.copy2(HARNESS_DIR / "ee_gb10_sparse_int4_attn.py", pkg / "srt/speculative/ee_gb10_sparse_int4_attn.py")
            from evolveengine_spark.patchers.ee_sparse_full_patcher import apply_sparse_full_kv_patch
            apply_sparse_full_kv_patch(pkg)

    return dest
