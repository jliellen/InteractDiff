#!/usr/bin/env bash
set -euo pipefail

PYTHON_CMD=${PYTHON_CMD:-python3}
DATA_DIR=${DATA_DIR:-data/full}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/interactdiff}
CHECKPOINT=${CHECKPOINT:-$OUTPUT_DIR/best.pt}
DEVICE=${DEVICE:-}

if [[ -z "$DEVICE" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    DEVICE=cuda
  else
    DEVICE=cpu
  fi
fi

$PYTHON_CMD -m interactdiff.sample \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$DATA_DIR" \
  --num-samples "${NUM_SAMPLES:-4}" \
  --anchor-stride "${ANCHOR_STRIDE:-36}" \
  --max-agents "${MAX_AGENTS:-2}" \
  --device "$DEVICE"
