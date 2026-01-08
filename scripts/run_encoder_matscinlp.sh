#!/bin/bash

CUDA_DEVICE=0

CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python ./curriculum_learning/encoder/matscinlp/main.py --basemodel ours --batch_size 4 --load_weight "./models/ckpt.pt"

# CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python ./curriculum_learning/encoder/matscinlp/main_eval.py --basemodel ours --batch_size 4 --load_weight "./models/ckpt.pt" --train_size 0.2 --epoch 5 --test_size 0.1
# CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python ./curriculum_learning/encoder/matscinlp/main_modeldir.py --basemodel ours --batch_size 4 --load_weight "./models/ckpt.pt"