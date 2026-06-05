#!/usr/bin/env bash
set -euo pipefail

PYTHON_CMD=${PYTHON_CMD:-python3}
DATA_DIR=${DATA_DIR:-data/full}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/interactdiff}
DEVICE=${DEVICE:-}

if [[ -z "$DEVICE" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    DEVICE=cuda
  else
    DEVICE=cpu
  fi
fi

HORIZON_STEPS=${HORIZON_STEPS:-36}
FUTURE_EVENT_SLOTS=${FUTURE_EVENT_SLOTS:-12}
PAST_EVENT_LEN=${PAST_EVENT_LEN:-32}
ANCHOR_STRIDE=${ANCHOR_STRIDE:-12}
BATCH_SIZE=${BATCH_SIZE:-64}
EPOCHS=${EPOCHS:-20}
LR=${LR:-0.001}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0001}
D_MODEL=${D_MODEL:-128}
N_HEADS=${N_HEADS:-4}
N_LAYERS=${N_LAYERS:-2}
DIFFUSION_STEPS=${DIFFUSION_STEPS:-50}

mkdir -p "$OUTPUT_DIR"

$PYTHON_CMD -m interactdiff.train \
  --data-dir "$DATA_DIR" \
  --horizon-steps "$HORIZON_STEPS" \
  --future-event-slots "$FUTURE_EVENT_SLOTS" \
  --past-event-len "$PAST_EVENT_LEN" \
  --anchor-stride "$ANCHOR_STRIDE" \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --d-model "$D_MODEL" \
  --n-heads "$N_HEADS" \
  --n-layers "$N_LAYERS" \
  --diffusion-steps "$DIFFUSION_STEPS" \
  --output-dir "$OUTPUT_DIR" \
  --device "$DEVICE"
