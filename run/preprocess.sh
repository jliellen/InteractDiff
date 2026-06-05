#!/usr/bin/env bash
set -euo pipefail

PYTHON_CMD=${PYTHON_CMD:-python3}
RUN_DIR=${RUN_DIR:-data/raw_run}
QUADTREE_DIR=${QUADTREE_DIR:-$RUN_DIR/derived_pr_quadtree}
CELL_TRAJ_DIR=${CELL_TRAJ_DIR:-data/cell_trajectories}

$PYTHON_CMD preprocess/build_pr_quadtree.py \
  --run-dir "$RUN_DIR" \
  --output-dir "$QUADTREE_DIR" \
  --skip-days "${SKIP_DAYS:-7}" \
  --keep-days "${KEEP_DAYS:-30}" \
  --capacity "${CAPACITY:-4}" \
  --max-depth "${MAX_DEPTH:-14}" \
  --gzip

$PYTHON_CMD preprocess/build_pr_cell_trajectories.py \
  --quadtree-dir "$QUADTREE_DIR" \
  --output-dir "$CELL_TRAJ_DIR" \
  --segment-mode "${SEGMENT_MODE:-full}" \
  --sequence-format "${SEQUENCE_FORMAT:-rle}" \
  --gzip
