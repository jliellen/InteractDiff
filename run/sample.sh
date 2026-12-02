#!/usr/bin/env bash
set -euo pipefail

PYTHON_CMD=${PYTHON_CMD:-python3}
DATA_DIR=${DATA_DIR:-data/full}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/interactdiff}
CHECKPOINT=${CHECKPOINT:-$OUTPUT_DIR/best.pt}
DEVICE=${DEVICE:-}

device_args=()
if [[ -n "$DEVICE" ]]; then
  device_args=(--device "$DEVICE")
fi

"$PYTHON_CMD" -m interactdiff.sample \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$DATA_DIR" \
  --num-samples "${NUM_SAMPLES:-4}" \
  --anchor-stride "${ANCHOR_STRIDE:-36}" \
  --max-agents "${MAX_AGENTS:-2}" \
  "${device_args[@]}"
