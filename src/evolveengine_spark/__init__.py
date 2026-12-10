"""EvolveEngine-Spark: Optimized SGLang 0.5.20 overlay engine for Spark-X2.6 + DSpark on GB10 (SM121)."""

from evolveengine_spark.builder import build_stage_a_engine_overlay
from evolveengine_spark.presets import (
    DEFAULT_SCHED_ENV,
    PRESETS,
    EnginePreset,
    build_preset_overlay,
    get_preset,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "DEFAULT_SCHED_ENV",
    "PRESETS",
    "EnginePreset",
    "build_preset_overlay",
    "build_stage_a_engine_overlay",
    "get_preset",
]
