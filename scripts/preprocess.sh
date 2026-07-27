#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the directory containing the raw Waymo split}"
: "${TARGET_DIR:?Set TARGET_DIR to the processed-data output directory}"

CUDA_VISIBLE_DEVICES="${1:-0}" python preprocess_main.py \
    --data_root "$DATA_ROOT" \
    --target_dir "$TARGET_DIR" \
    --split "training" \
    --process_keys "images" "lidar" "calib" "pose" "dynamic_masks" \
    --workers "1" \
    --scene_ids 21

# Example: DATA_ROOT=/path/to/raw TARGET_DIR=/path/to/processed \
#   bash scripts/preprocess.sh 0
