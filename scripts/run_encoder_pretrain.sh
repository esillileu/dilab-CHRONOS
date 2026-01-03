#!/bin/bash


CUDA_DEVICE=0
num_epochs=3

# data_path=./raw_data/datasets/preprocessed/Top-10/hop5_yeargap10_topk10
# model_save_path=./pretraining/save_models_sy_hp/Top-10/hop5_yeargap10_topk10_${num_epochs}epoch
# curriculum_num=5


# Whole Word Strategy

CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python -u ./curriculum_learning/encoder/pretraining/run_ours.py \
  --masking_strategy "whole" \
  --raw_masking 0.15 \
  --lr 1e-4 \
  --num_epochs $num_epochs \
  --curriculum_num $curriculum_num \
  --data_path $data_path  \
  --model_save_path $model_save_path

# CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python -u ./curriculum_learning/encoder/pretraining/run_ours.py \
#   --masking_strategy "whole" \
#   --raw_masking 0.3 \
#   --lr 3e-5 \
#   --num_epochs $num_epochs \
#   --curriculum_num $curriculum_num \
#   --data_path $data_path  \
#   --model_save_path $model_save_path



# Material Strategy

CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python -u ./curriculum_learning/encoder/pretraining/run_ours.py \
  --masking_strategy "material" \
  --masking_ratio 0.4 \
  --lr 1e-4 \
  --num_epochs $num_epochs \
  --curriculum_num $curriculum_num \
  --data_path $data_path  \
  --model_save_path $model_save_path

