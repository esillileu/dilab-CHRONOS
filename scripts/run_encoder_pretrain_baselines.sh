#!/bin/bash
set -euo pipefail

# ====== USER CONFIG ======
CUDA_DEVICE=${CUDA_DEVICE:-3}
SCRIPT="./curriculum_learning/encoder/pretraining/run_baseline.py"

DATA_PATH="./raw_data/hop5_yeargap10_topk5/all_train_data.pkl"
CACHE_DIR="./cache"
# =========================

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"

# 1) material, curriculum_num=3, masking_ratio=0.40
SAVE_DIR="./pretraining/save_models/baseline/entity"

python -u "${SCRIPT}" \
  --masking_strategy "material" \
  --masking_ratio 0.4 \
  --curriculum_num 3 \
  --data_path "${DATA_PATH}" \
  --cache_dir "${CACHE_DIR}" \
  --model_save_path "${SAVE_DIR}"

# 2) curriculum, curriculum_num=3, masking_ratio=0.15
SAVE_DIR="./pretraining/save_models/baseline/melt"

python -u "${SCRIPT}" \
  --masking_strategy "curriculum" \
  --masking_ratio 0.15 \
  --curriculum_num 3 \
  --data_path "${DATA_PATH}" \
  --cache_dir "${CACHE_DIR}" \
  --model_save_path "${SAVE_DIR}"

# 3) whole, curriculum_num=3, masking_ratio=0.15
SAVE_DIR="./pretraining/save_models/baseline/whole"

python -u "${SCRIPT}" \
  --masking_strategy "whole" \
  --masking_ratio 0.15 \
  --curriculum_num 3 \
  --data_path "${DATA_PATH}" \
  --cache_dir "${CACHE_DIR}" \
  --model_save_path "${SAVE_DIR}"
