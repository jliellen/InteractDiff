#!/usr/bin/env bash
set -euo pipefail

PYTHON_CMD=${PYTHON_CMD:-python3}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/toy_experiment}
DEVICE=${DEVICE:-cpu}

$PYTHON_CMD -m interactdiff.train \
  --toy \
  --horizon-steps 10 \
  --future-event-slots 5 \
  --past-event-len 16 \
  --batch-size 32 \
  --epochs "${EPOCHS:-1}" \
  --output-dir "$OUTPUT_DIR" \
  --device "$DEVICE"

$PYTHON_CMD -m interactdiff.evaluate \
  --toy \
  --checkpoint "$OUTPUT_DIR/best.pt" \
  --batch-size 64 \
  --split all \
  --device "$DEVICE" \
  --output-json "$OUTPUT_DIR/toy_metrics.json"
