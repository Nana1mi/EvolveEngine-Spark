"""Named certified presets for EvolveEngine-Spark on NVIDIA GB10 (SM121)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evolveengine_spark.builder import build_stage_a_engine_overlay

DEFAULT_SCHED_ENV: dict[str, str] = {
    "EE_HOT_SHORT_MAX_TOKENS": "256",
    "EE_HOT_SHORT_STEP_BUDGET": "256",
    "EE_HOT_SHORT_MIN_CHUNK_RATIO": "0.75",
    "EE_IDLE_PREFILL_CHUNK_SIZE": "8192",
    "EE_SKIP_MIXED_MAX_TOKENS": "384",
}

_B2_BASE_KWARGS: dict[str, Any] = {
    "enable_dspark": True,
    "swa_verify_mode": "triton_gqa_mq",
    "enable_fast_plan": True,
    "enable_fast_accept": True,
    "enable_fused_markov": True,
    "enable_fp8_draft": True,
    "enable_sched_patch": True,
    "enable_draft_swa_kv": True,
    "enable_swa_prompt_retain": True,
    "enable_sm121_fp8_gemm": True,
    "enable_sm121_bf16_lmhead": True,
    "enable_fused_gproj": True,
    "enable_fused_gelu_fp8": False,
    "enable_fused_kv_store": True,
    "enable_triton_full_attn": False,
    "enable_triton_draft_swa": True,
    "with_probe_hooks": False,
    "enable_step_profiler": False,
}


@dataclass(frozen=True)
class EnginePreset:
    name: str
    description: str
    target_kv_precision: str
    max_spec_width: int
    builder_kwargs: dict[str, Any]
    env: dict[str, str]
    recommended_sglang_args: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _common_sglang_args(
    max_k: int,
    *,
    swa_ratio: float = 0.25,
    mem_fraction: float = 0.77,
    cuda_graph_max_bs: int | None = None,
) -> list[str]:
    args = [
        "--context-length", "262144",
        "--kv-cache-dtype", "fp8_e4m3",
        "--swa-full-tokens-ratio", str(swa_ratio),
        "--mem-fraction-static", str(mem_fraction),
        "--attention-backend", "flashinfer",
        "--sampling-backend", "flashinfer",
        "--page-size", "1",
        "--chunked-prefill-size", "1024",
        "--enable-mixed-chunk",
        "--schedule-policy", "lpm",
        "--stream-interval", "1",
        "--decode-log-interval", "20",
        "--enable-metrics",
        "--speculative-algorithm", "DSPARK",
        "--speculative-num-draft-tokens", str(max_k + 1),
        "--min-free-slots-delay", "1",
    ]
    if cuda_graph_max_bs is not None:
        args.extend(["--cuda-graph-max-bs-decode", str(int(cuda_graph_max_bs))])
    return args


PRESETS: dict[str, EnginePreset] = {
    "sparse-cr64-cal-aggq-anchor-22k": EnginePreset(
        name="sparse-cr64-cal-aggq-anchor-22k",
        description=(
            "v5.1 Recommended Quality-First Calibrated AggQ-Anchor Preset (Official zero-training Spark DSpark): "
            "7L Full Mixed BF16(Sink-128+Rec-256) + Sparse INT4-G64+FWHT with Calibrated Query Pre-Aggregation "
            "(S=128 post-FP8 variance scaling + linear MeanG consensus averaging, 1-dot Stage-1, separate q and |q| terms), "
            "strictly window-conditional causal Anchor pooling (0.000000 future-draft leakage), fixed 22K budget "
            "(22,528 tok, Batch-AdaK disabled), page-verified summary cache, and Dual-CG short-context bypass."
        ),
        target_kv_precision="7L Full Sparse Mixed (Sink-128+Rec-256 BF16 + CR64 Calibrated AggQ-Anchor Fixed-22K INT4) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "22528",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_AGG_MODE": "aggq",
            "EE_SPARSE_POOL": "anchor",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.0",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "44",
            "EE_SPARSE_MAX_CTX": "266240",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.08, mem_fraction=0.84, cuda_graph_max_bs=40),
    ),
    "sparse-cr64-cal-aggq-anchor-16k": EnginePreset(
        name="sparse-cr64-cal-aggq-anchor-16k",
        description=(
            "v5.1 Throughput-Balanced Calibrated AggQ-Anchor Preset (Official zero-training Spark DSpark): "
            "7L Full Mixed BF16(Sink-128+Rec-256) + Sparse INT4-G64+FWHT with Calibrated Query Pre-Aggregation "
            "(S=128 post-FP8 variance scaling + linear MeanG consensus averaging, 1-dot Stage-1), strictly window-conditional "
            "causal Anchor pooling, fixed 16K budget (16,384 tok, Batch-AdaK disabled), page-verified summary cache, and Dual-CG bypass."
        ),
        target_kv_precision="7L Full Sparse Mixed (Sink-128+Rec-256 BF16 + CR64 Calibrated AggQ-Anchor Fixed-16K INT4) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "16384",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_AGG_MODE": "aggq",
            "EE_SPARSE_POOL": "anchor",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.0",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "44",
            "EE_SPARSE_MAX_CTX": "266240",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.08, mem_fraction=0.84, cuda_graph_max_bs=40),
    ),
    "sparse-cr64-anchor-22k": EnginePreset(
        name="sparse-cr64-anchor-22k",
        description=(
            "v4 Paper Causality-First Fixed-Budget Long-Context Preset (default zero-training Official Spark DSpark): "
            "7L Full Mixed BF16(Sink-128+Rec-256) + Sparse INT4-G64+FWHT with Single-Pass Sampled-Moment Z-Score (S=128), "
            "FP8 CR-Bound (alpha=0.65), strictly window-conditional causal Anchor pooling (0.000000 future-draft leakage), "
            "fixed 22K budget (22,528 tok, Batch-AdaK disabled), per-block boundary page-verified summary cache, "
            "and zero-overhead short-context dense bypass (seq_len<=budget)."
        ),
        target_kv_precision="7L Full Sparse Mixed (Sink-128+Rec-256 BF16 + CR64 Anchor Fixed-22K INT4) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "22528",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_POOL": "anchor",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.0",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "44",
            "EE_SPARSE_MAX_CTX": "266240",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.08, mem_fraction=0.84, cuda_graph_max_bs=40),
    ),
    "sparse-cr64-mean-22k": EnginePreset(
        name="sparse-cr64-mean-22k",
        description=(
            "v4 Paper Long-Context Quality-Priority Preset (Fixed-22K, default zero-training Official Spark DSpark): "
            "7L Full Mixed BF16(Sink-128+Rec-256) + Sparse INT4-G64+FWHT with Single-Pass Sampled-Moment Z-Score (S=128), "
            "FP8 CR-Bound (alpha=0.65), Shared Multi-Query MeanPool, fixed 22K budget (22,528 tok, Batch-AdaK disabled), "
            "per-block boundary page-verified summary cache, and zero-overhead short-context dense bypass. "
            "Official DSpark 20x256K: 1,406.9 whole TPS, 20/20 unseen Needle (fix256 & natEOS), top long-ZH >=64K recall/F1."
        ),
        target_kv_precision="7L Full Sparse Mixed (Sink-128+Rec-256 BF16 + CR64 MeanPool Fixed-22K INT4) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "22528",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_POOL": "mean",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.0",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "44",
            "EE_SPARSE_MAX_CTX": "266240",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.08, mem_fraction=0.84, cuda_graph_max_bs=40),
    ),
    "sparse-cr64-mean-16k": EnginePreset(
        name="sparse-cr64-mean-16k",
        description=(
            "v4 Paper Long-Context Throughput-Priority Preset (Fixed-16K, default zero-training Official Spark DSpark): "
            "7L Full Mixed BF16(Sink-128+Rec-256) + Sparse INT4-G64+FWHT with Single-Pass Sampled-Moment Z-Score (S=128), "
            "FP8 CR-Bound (alpha=0.65), Shared Multi-Query MeanPool, fixed 16K budget (16,384 tok, Batch-AdaK disabled), "
            "per-block boundary page-verified summary cache, and zero-overhead short-context dense bypass. "
            "Official DSpark 20x256K: 1,596.4 whole TPS; passes -1.5 pp NI on overall sealed Q480 (42.08% vs 40.42% dense, "
            "LCB95=-1.12pp, ~26% sparse steps) and achieves 20/20 unseen 256K Needle (fix256 & natEOS)."
        ),
        target_kv_precision="7L Full Sparse Mixed (Sink-128+Rec-256 BF16 + CR64 MeanPool Fixed-16K INT4) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "16384",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_POOL": "mean",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.0",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "44",
            "EE_SPARSE_MAX_CTX": "266240",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.08, mem_fraction=0.84, cuda_graph_max_bs=40),
    ),
    "b5-sparse-cr64-badak-256k": EnginePreset(
        name="b5-sparse-cr64-badak-256k",
        description=(
            "Optional Adaptive-Budget Long-Context Tier (Appendix B Batch-AdaK 16K<->32K, 20-40 x 256K independent users, "
            "default zero-training Official Spark DSpark): 7L Full Mixed BF16(Sink-128+Rec-256)+Sparse INT4-G64+FWHT "
            "with Single-Pass Sampled-Moment FP32-centered Z-Score (S=128), FP8 CR-Bound (alpha=0.65), Shared Multi-Query "
            "MeanPool, Batch-AdaK (delta_Q>0.33), per-block boundary page-verified summary cache, and short-context dense bypass. "
            "Note: Batch-AdaK trades strict window-conditional causality and fixed-budget consistency for dynamic budget expansion."
        ),
        target_kv_precision="7L Full Sparse Mixed (Sink-128+Rec-256 BF16 + CR64 Batch-AdaK 16K<->32K INT4) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "16384",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_POOL": "mean",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.33",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "44",
            "EE_SPARSE_MAX_CTX": "266240",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.08, mem_fraction=0.84, cuda_graph_max_bs=40),
    ),
    "b5-sparse-cr64-badak-office": EnginePreset(
        name="b5-sparse-cr64-badak-office",
        description=(
            "Phase B5-B7 Unified High-Concurrency Office & 64K Tier (up to 48 concurrent users, default zero-training "
            "Official Spark DSpark): automatically bypasses to exact Dense B4 Mixed INT4 on short contexts (<=16K, "
            "0.000ms GPU overhead via dual CUDA Graphs) and engages CR64 MeanPool + Batch-AdaK (16K<->32K) on >16K "
            "(48x64K: 1,965-2,177 whole / 2,480-3,033 steady TPS, +41%-+56% over Dense)."
        ),
        target_kv_precision="7L Full Adaptive Sparse/Dense Mixed (Bypass <=16K; CR64 Batch-AdaK >16K) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
            "enable_sparse_full_kv": True,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "auto",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
            "EE_INT4_SINK_CAP": "16384",
            "EE_INT4_REC_CAP": "32768",
            "EE_SPARSE_BUDGET": "16384",
            "EE_SPARSE_MAX_BUDGET": "65536",
            "EE_SPARSE_B_BLK": "64",
            "EE_SPARSE_SCORER": "cr",
            "EE_SPARSE_ALPHA_RAD": "0.65",
            "EE_SPARSE_CAL_MODE": "zscore",
            "EE_SPARSE_POOL": "mean",
            "EE_SPARSE_FUSED_STAGE1": "1",
            "EE_SPARSE_SUM_FP8": "1",
            "EE_SPARSE_VAR_MODE": "sub128",
            "EE_SPARSE_ADA_MODE": "batch",
            "EE_SPARSE_ADA_THRESH": "0.33",
            "EE_SPARSE_ADA_HIGH_BUDGET": "32768",
            "EE_SPARSE_SHORT_BYPASS": "1",
            "EE_SPARSE_MAX_REQ": "56",
            "EE_SPARSE_MAX_CTX": "69632",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.14, mem_fraction=0.82, cuda_graph_max_bs=64),
    ),
    "b4-mixed-int4-dynk": EnginePreset(
        name="b4-mixed-int4-dynk",
        description=(
            "Phase B4 Mixed-Precision champion (OPT-011): Exact BF16 Sink-128 + Recent-256 sidecar (448 MiB) "
            "+ zero-branch INT4-G64+FWHT body on 7L Full Attention + 21L FP8 SWA + V2 mixed dispatch "
            "+ Dynamic K (HIGH_BS_K=6) + W4A8/INT4 Draft. Recovers EN LongBench-v2 (+7.5 pp) while boosting W4 (+5.0%)."
        ),
        target_kv_precision="7L Full Mixed (Sink-128 BF16 + Recent-256 BF16 + Body INT4-G64+FWHT) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "auto",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.16, mem_fraction=0.80),
    ),
    "b4-mixed-int4-k6-256k": EnginePreset(
        name="b4-mixed-int4-k6-256k",
        description=(
            "Phase B4 20x256K full-hot record profile (566.75 TPS hot decode, 20/20 Needle, 100% cache hit): "
            "Exact BF16 Sink-128 + Recent-256 + Body INT4-G64+FWHT, locked K=6 (EE_DYNK_POLICY=fixed_6), "
            "swa_ratio=0.12, mem_fraction=0.80."
        ),
        target_kv_precision="7L Full Mixed (Sink-128 BF16 + Recent-256 BF16 + Body INT4-G64+FWHT) / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 128,
            "int4_full_recent_tokens": 256,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "fixed_6",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "128",
            "EE_INT4_RECENT_TOKENS": "256",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.12, mem_fraction=0.80),
    ),
    "b3-fp8-lossless": EnginePreset(
        name="b3-fp8-lossless",
        description=(
            "Default Target-KV lossless champion: Dynamic K(B, L, ema) + W4A8 FP8 draft lm_head "
            "+ fused INT4 Markov + 26L Triton SWA + 28L FP8 KV."
        ),
        target_kv_precision="fp8_e4m3 (28L FP8, Target KV unmodified)",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": False,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "auto",
            "EE_DYNK_HIGH_BS_K": "4",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.25),
    ),
    "b3-int4-k6": EnginePreset(
        name="b3-int4-k6",
        description=(
            "High-throughput & long-context champion (fixed K=6): 7L Full Attention INT4-G64 + FWHT "
            "with V2 3-way mixed prefill dispatch + 21L FP8 SWA + W4A8/INT4 Draft."
        ),
        target_kv_precision="7L Full INT4-G64+FWHT / 21L SWA FP8",
        max_spec_width=6,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": False,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 0,
            "int4_full_recent_tokens": 0,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_INT4_SINK_TOKENS": "0",
            "EE_INT4_RECENT_TOKENS": "0",
        },
        recommended_sglang_args=_common_sglang_args(6, swa_ratio=0.25),
    ),
    "b3-int4-dynk": EnginePreset(
        name="b3-int4-dynk",
        description=(
            "Mixed-workload & Dynamic-K INT4 champion: 7L Full INT4-G64 + FWHT + V2 mixed dispatch "
            "+ Dynamic K(B, L, ema) in {7, 6, 4, 2, 0} + W4A8/INT4 Draft."
        ),
        target_kv_precision="7L Full INT4-G64+FWHT / 21L SWA FP8",
        max_spec_width=7,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": True,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 0,
            "int4_full_recent_tokens": 0,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_DYNK_POLICY": "auto",
            "EE_DYNK_HIGH_BS_K": "6",
            "EE_INT4_SINK_TOKENS": "0",
            "EE_INT4_RECENT_TOKENS": "0",
        },
        recommended_sglang_args=_common_sglang_args(7, swa_ratio=0.25),
    ),
    "b3-int4-k6-256k": EnginePreset(
        name="b3-int4-k6-256k",
        description=(
            "20x256K full-hot residency profile (swa_ratio=0.12, mem_fraction=0.80): "
            "same engine stack as b3-int4-k6 tuned for 12.3M Full KV slots."
        ),
        target_kv_precision="7L Full INT4-G64+FWHT / 21L SWA FP8",
        max_spec_width=6,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": False,
            "enable_draft_int4_opt": True,
            "enable_int4_full_kv": True,
            "int4_full_group_size": 64,
            "int4_full_fwht_k": True,
            "int4_full_sink_tokens": 0,
            "int4_full_recent_tokens": 0,
        },
        env={
            **DEFAULT_SCHED_ENV,
            "EE_INT4_SINK_TOKENS": "0",
            "EE_INT4_RECENT_TOKENS": "0",
        },
        recommended_sglang_args=_common_sglang_args(6, swa_ratio=0.12, mem_fraction=0.80),
    ),
    "b2-k4-baseline": EnginePreset(
        name="b2-k4-baseline",
        description=(
            "B2 paired reference baseline (fixed K=4, FP8 Draft, 28L FP8 KV, 26L Triton SWA, "
            "SM121 FP8 GEMM + BF16 LM Head + selective mixed-chunk scheduler)."
        ),
        target_kv_precision="fp8_e4m3 (28L FP8)",
        max_spec_width=4,
        builder_kwargs={
            **_B2_BASE_KWARGS,
            "enable_dynamic_k": False,
            "enable_draft_int4_opt": False,
            "enable_int4_full_kv": False,
        },
        env=dict(DEFAULT_SCHED_ENV),
        recommended_sglang_args=_common_sglang_args(4, swa_ratio=0.25),
    ),
}


def get_preset(name: str) -> EnginePreset:
    if name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown preset {name!r}. Available presets: {valid}")
    return PRESETS[name]


def build_preset_overlay(
    dest: Path | str,
    preset_name: str = "b3-fp8-lossless",
    *,
    with_probe_hooks: bool | None = None,
    enable_step_profiler: bool | None = None,
    **overrides: Any,
) -> Path:
    """Build an SGLang 0.5.20 overlay directory for a named certified preset."""
    preset = get_preset(preset_name)
    kwargs = dict(preset.builder_kwargs)
    if with_probe_hooks is not None:
        kwargs["with_probe_hooks"] = with_probe_hooks
    if enable_step_profiler is not None:
        kwargs["enable_step_profiler"] = enable_step_profiler
    kwargs.update(overrides)
    return build_stage_a_engine_overlay(Path(dest), **kwargs)
