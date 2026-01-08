#!/bin/bash
set -e

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# =========================================================
# =========================================================

CUDA_DEVICE=0
HF_TOKEN="TOKEN"

MODEL_NAME="meta-llama/Llama-3.2-1B"
DATA_PATH="/Top-5/hop5_yeargap10_topk5"
SAVE_PATH="./pretraining_llama/save_models/CPT_DIR"

curriculum_num=5
NUM_EPOCHS=3
LR=2e-4
SEQ_LEN=1024
MICRO_BATCH_SIZE=8
GLOBAL_BATCH_SIZE=128

# 0: Curriculum Learning (CHRONOS)
# 1: Combined Random (Baseline)
COMBINE_ALL_HOPS=1
SHUFFLE_HOP_ORDER=1

USE_LORA=1
LORA_TARGET="attn_mlp"  # "attn" or "attn_mlp"
LORA_R=32
LORA_ALPHA=64
LORA_DROPOUT=0.1
TRAIN_EMBEDDINGS=0

USE_BF16=1

# =========================================================
# =========================================================
NO_MERGE_FINAL=1

# =========================================================
# =========================================================

mkdir -p "$SAVE_PATH"

ARGS=(
    --model_name "$MODEL_NAME"
    --hf_token "$HF_TOKEN"
    --data_path "$DATA_PATH"
    --model_save_path "$SAVE_PATH"
    --num_epochs "$NUM_EPOCHS"
    --lr "$LR"
    --seq_len "$SEQ_LEN"
    --micro_batch_size "$MICRO_BATCH_SIZE"
    --global_batch_size "$GLOBAL_BATCH_SIZE"
    --curriculum_num "$curriculum_num"
    --warmup_ratio 0.048
    --log_interval 200
    --seed 42
)

if [ "$COMBINE_ALL_HOPS" -eq 1 ]; then
    echo ">>> Training Mode: COMBINED (Random Baseline)"
    ARGS+=(--combine_all_hops)
    if [ "$SHUFFLE_HOP_ORDER" -eq 1 ]; then
        ARGS+=(--shuffle_hop_order)
    fi
else
    echo ">>> Training Mode: CURRICULUM (CHRONOS)"
fi

if [ "$USE_BF16" -eq 1 ]; then
    ARGS+=(--bf16)
else
    ARGS+=(--fp16)
fi

if [ "$USE_LORA" -eq 1 ]; then
    echo ">>> LoRA Training Enabled"
    ARGS+=(
        --use_lora
        --lora_target "$LORA_TARGET"
        --lora_r "$LORA_R"
        --lora_alpha "$LORA_ALPHA"
        --lora_dropout "$LORA_DROPOUT"
    )
    if [ "$TRAIN_EMBEDDINGS" -eq 1 ]; then
        ARGS+=(--train_embeddings)
    fi
    
    if [ "$NO_MERGE_FINAL" -eq 1 ]; then
        echo ">>> Stacked LoRA Mode: Adapter will be saved WITHOUT merging"
        ARGS+=(--no_merge_final)
    else
        echo ">>> Merge Mode: Adapter will be merged into base weights"
    fi
fi

# =========================================================
# =========================================================

echo "=============================================="
echo "CPT (Continual Pre-Training) with LoRA"
echo "=============================================="
echo "Model:    $MODEL_NAME"
echo "Dataset:  $DATA_PATH"
echo "Output:   $SAVE_PATH"
echo "LoRA:     r=$LORA_R, alpha=$LORA_ALPHA, target=$LORA_TARGET"
echo "Stacked:  NO_MERGE_FINAL=$NO_MERGE_FINAL"
echo "GPU:      $CUDA_DEVICE"
echo "=============================================="

CUDA_VISIBLE_DEVICES=$CUDA_DEVICE \
python -u ./pretraining_llama/ours_llama_lora_split.py "${ARGS[@]}"

echo ""
echo "=============================================="
echo "CPT Complete!"
if [ "$NO_MERGE_FINAL" -eq 1 ]; then
    echo "Adapter saved to: $SAVE_PATH/final_model"
    echo ""
    echo "Next step - Run SFT with Stacked LoRA:"
    echo "  bash run_matscinlp_stacked_lora.sh"
fi
echo "=============================================="