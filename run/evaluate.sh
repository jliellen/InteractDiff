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

BATCH_SIZE=${BATCH_SIZE:-512}
ANCHOR_STRIDE=${ANCHOR_STRIDE:-36}
SPLIT=${SPLIT:-test}
MIN_OVERLAP_STEPS=${MIN_OVERLAP_STEPS:-1}
WEAK_PARENT_LEVELS=${WEAK_PARENT_LEVELS:-1}
OUTPUT_JSON=${OUTPUT_JSON:-$OUTPUT_DIR/test_metrics.json}

"$PYTHON_CMD" -m interactdiff.evaluate \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$DATA_DIR" \
  --anchor-stride "$ANCHOR_STRIDE" \
  --batch-size "$BATCH_SIZE" \
  --split "$SPLIT" \
  --test-agent-partition "${TEST_AGENT_PARTITION:-non_heldout}" \
  --min-overlap-steps "$MIN_OVERLAP_STEPS" \
  --weak-parent-levels "$WEAK_PARENT_LEVELS" \
  --progress-every 20 \
  "${device_args[@]}" \
  --output-json "$OUTPUT_JSON"
