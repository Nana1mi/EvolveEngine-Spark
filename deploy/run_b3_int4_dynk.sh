#!/usr/bin/env bash
# Turnkey reproduction script: b3-int4-dynk (Mixed-Workload Dynamic K + INT4 Full KV Champion)
# Target KV: 7L Full INT4-G64+FWHT (V2 3-way mixed dispatch) + 21L SWA FP8 | Dynamic K (HIGH_BS_K=6) | W4A8/INT4 Draft
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?Set DRAFT_MODEL_PATH=/path/to/dspark-draft-dir}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-20}"
OVERLAY_DIR="${OVERLAY_DIR:-./.overlays/b3-int4-dynk}"
BRIDGE_DIR="${BRIDGE_DIR:-./.overlays/draft_bridge_k7}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# 1. Ensure draft checkpoint config matches max_spec_width=7
"${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_draft_width_bridge.py" \
  --src "${DRAFT_MODEL_PATH}" --width 7 --out "${BRIDGE_DIR}"

# 2. Build overlay and launch SGLang 0.5.20 with exact certified flags & EE_* env vars
exec "${PYTHON_BIN}" -m evolveengine_spark.cli launch \
  --preset b3-int4-dynk \
  --model-path "${MODEL_PATH}" \
  --draft-model-path "${BRIDGE_DIR}" \
  --overlay-dir "${OVERLAY_DIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --python "${PYTHON_BIN}" \
  "$@"
