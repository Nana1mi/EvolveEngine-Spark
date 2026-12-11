#!/usr/bin/env bash
# Turnkey reproduction script: b5-sparse-cr64-badak-office (Unified 48-User Office & 64K Tier)
# Default draft: Official unmodified Spark DSpark (ZERO custom LoRA training required!)
# Behavior:
#   - <=16K batches: Zero-overhead dual CUDA-Graph bypass to exact Dense B4 Mixed INT4 (0.000ms sparse tax)
#   - >16K batches:  0-Pass Z-Score + FP8 CR-Bound (alpha=0.65) + Shared MeanPool + Batch-AdaK (16K<->32K)
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?Set DRAFT_MODEL_PATH=/path/to/official-dspark-draft-dir}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-48}"
OVERLAY_DIR="${OVERLAY_DIR:-./.overlays/b5-sparse-cr64-badak-office}"
BRIDGE_DIR="${BRIDGE_DIR:-./.overlays/official_dspark_bridge_k7}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# 1. Ensure official DSpark draft checkpoint config matches max_spec_width=7 (Dynamic K auto, HIGH_BS_K=6)
"${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_draft_width_bridge.py" \
  --src "${DRAFT_MODEL_PATH}" --width 7 --out "${BRIDGE_DIR}"

# 2. Build overlay and launch SGLang 0.5.20 with certified 48-user Unified Sparse/Dense Bypass flags
exec "${PYTHON_BIN}" -m evolveengine_spark.cli launch \
  --preset b5-sparse-cr64-badak-office \
  --model-path "${MODEL_PATH}" \
  --draft-model-path "${BRIDGE_DIR}" \
  --overlay-dir "${OVERLAY_DIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --python "${PYTHON_BIN}" \
  "$@"
