#!/bin/bash

# model_save_dir은 필수 인자라 더미 경로를 주지만, 실제 모델 저장은 안 함
model_save_dir=./ner/model/temp_ignore/
cache_dir=.cache/

# 평가할 체크포인트 리스트
Load_Weight=(
    # "model.pt"

)

for load_weight in "${Load_Weight[@]}"; do
    echo "=================================================================="
    echo ">>> Evaluating Checkpoint: $load_weight"
    echo "=================================================================="

    for model_name in scibert; do
        arch=bert # architecture 루프 제거 및 고정
        
        # 1. SOFC Slot Task (Fold 5 고정, LR 5e-5 고정)
        # 'sofc', 'sofc_slot', 'matscholar'
        # 5e-5 7.5e-5 1e-4
        for dataset in sofc sofc_slot; do
            fold=5 # Fold 고정
            echo "Running: $model_name $arch $dataset (Fold $fold)"
            
            # --preds_save_dir 인자를 제거했습니다.
            CUDA_VISIBLE_DEVICES=0 python -u ./ner/ner.py \
                --model_name $model_name \
                --model_save_dir $model_save_dir \
                --cache_dir $cache_dir \
                --architecture $arch \
                --dataset_name $dataset \
                --fold_num $fold \
                --load_weight "$load_weight" \
                --lm_lrs 5e-5 \
                --seeds 0 1 2
        done

        # 2. Matscholar Task
        echo "Running: $model_name $arch matscholar"
        CUDA_VISIBLE_DEVICES=0 python -u ./ner/ner.py \
            --model_name $model_name \
            --model_save_dir $model_save_dir \
            --cache_dir $cache_dir \
            --architecture $arch \
            --dataset_name matscholar \
            --load_weight "$load_weight" \
            --lm_lrs 5e-5 \
            --seeds 0 1 2
    done
done




model_save_dir=./cls/model/
preds_save_dir=./cls/preds/
cache_dir=.cache/

model_name=scibert

Load_Weight=(
    # "model.pt"

)

for load_weight in "${Load_Weight[@]}"; 
do
    CUDA_VISIBLE_DEVICES=0 python -u ./cls/cls.py --model_name $model_name --model_save_dir $model_save_dir --preds_save_dir $preds_save_dir --cache_dir $cache_dir --load_weight $load_weight
done