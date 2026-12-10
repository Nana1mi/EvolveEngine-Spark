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


def _common_sglang_args(max_k: int, *, swa_ratio: float = 0.25, mem_fraction: float = 0.77) -> list[str]:
    return [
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


PRESETS: dict[str, EnginePreset] = {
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
