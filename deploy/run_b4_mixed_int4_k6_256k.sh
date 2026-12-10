#!/usr/bin/env bash
# Turnkey reproduction script: b4-mixed-int4-k6-256k (Phase B4 20x256K 566.75 TPS Record Full-Hot Profile)
# Target KV: 7L Full Mixed (Sink-128 BF16 + Recent-256 BF16 + Body INT4-G64+FWHT) + 21L SWA FP8
# Locked K=6 via EE_DYNK_POLICY=fixed_6 | --swa-full-tokens-ratio 0.12 | --mem-fraction-static 0.80
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/Spark-X2.6-1.7B-FP8}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?Set DRAFT_MODEL_PATH=/path/to/dspark-draft-dir}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-20}"
OVERLAY_DIR="${OVERLAY_DIR:-./.overlays/b4-mixed-int4-k6-256k}"
BRIDGE_DIR="${BRIDGE_DIR:-./.overlays/draft_bridge_k7}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# 1. Ensure draft checkpoint config matches max_spec_width=7 (K=6 locked via EE_DYNK_POLICY=fixed_6)
"${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_draft_width_bridge.py" \
  --src "${DRAFT_MODEL_PATH}" --width 7 --out "${BRIDGE_DIR}"

# 2. Build overlay and launch SGLang 0.5.20 with exact certified 20x256K B4 mixed-KV flags & EE_* env vars
exec "${PYTHON_BIN}" -m evolveengine_spark.cli launch \
  --preset b4-mixed-int4-k6-256k \
  --model-path "${MODEL_PATH}" \
  --draft-model-path "${BRIDGE_DIR}" \
  --overlay-dir "${OVERLAY_DIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --python "${PYTHON_BIN}" \
  "$@"
