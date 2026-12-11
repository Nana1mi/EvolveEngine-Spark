#!/usr/bin/env bash
# Turnkey reproduction script: b5-sparse-cr64-badak-256k (Long-Context Acceleration Tier: 20-40 x 256K)
# Default draft: Official unmodified Spark DSpark (ZERO custom LoRA training required!)
# Target KV: 7L Full Mixed BF16(Sink-128+Recent-256) + Sparse INT4-G64+FWHT Body (CR-Bound alpha=0.65,
#            0-Pass FP32-centered Z-Score, Shared MeanPool, Batch-AdaK 16K<->32K, Short-Context Dense Bypass)
#            + 21L SWA FP8.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?Set DRAFT_MODEL_PATH=/path/to/official-dspark-draft-dir}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-40}"
OVERLAY_DIR="${OVERLAY_DIR:-./.overlays/b5-sparse-cr64-badak-256k}"
BRIDGE_DIR="${BRIDGE_DIR:-./.overlays/official_dspark_bridge_k7}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# 1. Ensure official DSpark draft checkpoint config matches max_spec_width=7 (K=6 locked via EE_DYNK_POLICY=fixed_6)
"${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_draft_width_bridge.py" \
  --src "${DRAFT_MODEL_PATH}" --width 7 --out "${BRIDGE_DIR}"

# 2. Build overlay and launch SGLang 0.5.20 with certified 20-40x256K Sparse Batch-AdaK flags & EE_* env vars
exec "${PYTHON_BIN}" -m evolveengine_spark.cli launch \
  --preset b5-sparse-cr64-badak-256k \
  --model-path "${MODEL_PATH}" \
  --draft-model-path "${BRIDGE_DIR}" \
  --overlay-dir "${OVERLAY_DIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --python "${PYTHON_BIN}" \
  "$@"
