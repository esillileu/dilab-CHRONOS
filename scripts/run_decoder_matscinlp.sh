#!/bin/bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

# =========================================================
# =========================================================

CUDA_DEVICE=0

export HF_TOKEN="TOKEN"

# =========================================================
# =========================================================

# ─────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────
MODE="stacked_lora"
BASE_MODEL="meta-llama/Llama-3.2-1B"
CPT_ADAPTER_PATH="./pretraining_llama/save_models/CPT_DIR/final_model"

# # ─────────────────────────────────────────────────────────
# # ─────────────────────────────────────────────────────────
# MODE="single_lora"
# BASE_MODEL="meta-llama/Llama-3.2-1B"
# CPT_ADAPTER_PATH=""

# # ─────────────────────────────────────────────────────────
# # [Mode 3] Full Fine-tuning on Merged CPT Model
# # ─────────────────────────────────────────────────────────
# MODE="full_ft_merged"
# BASE_MODEL="/path/to/merged_cpt_model/final_model"
# CPT_ADAPTER_PATH=""

# # ─────────────────────────────────────────────────────────
# # ─────────────────────────────────────────────────────────
# MODE="full_ft_baseline"
# BASE_MODEL="meta-llama/Llama-3.2-1B"
# CPT_ADAPTER_PATH=""

# =========================================================
# =========================================================

# [Training]
LR=1e-4
MICRO_BATCH=4
GRAD_ACCUM=1
EVAL_BATCH=32
MAX_LENGTH=1024
MAX_NEW_TOKENS=64
SEED=42
EPOCH=20

TRAIN_SIZE=0.01
TEST_SIZE=""

# =========================================================
# =========================================================

SFT_LORA_TARGET="attn"
SFT_LORA_R=32
SFT_LORA_ALPHA=64
SFT_LORA_DROPOUT=0.1

# =========================================================
# =========================================================

USE_FLASH_ATTN=1
GRADIENT_CHECKPOINTING=1
EVAL_EACH_EPOCH=0

# =========================================================
# =========================================================

ARGS=(
    --load_weight "$BASE_MODEL"
    --batch_size "$MICRO_BATCH"
    --grad_accum "$GRAD_ACCUM"
    --eval_batch_size "$EVAL_BATCH"
    --epoch "$EPOCH"
    --lr "$LR"
    --train_size "$TRAIN_SIZE"
    --setting "low_resource"
    --explanation_type "schema"
    --max_length "$MAX_LENGTH"
    --max_new_tokens "$MAX_NEW_TOKENS"
    --seed "$SEED"
    --run_name "$MODE"
)

if [ -n "$TEST_SIZE" ]; then
    ARGS+=(--test_size "$TEST_SIZE")
    echo ">>> Fixed split: train=$TRAIN_SIZE, test=$TEST_SIZE"
else
    echo ">>> Dynamic split: train=$TRAIN_SIZE, test=remaining"
fi

# Flash Attention
if [ "$USE_FLASH_ATTN" -eq 1 ]; then
    ARGS+=(--use_flash_attention)
else
    ARGS+=(--no_flash_attention)
fi

# Gradient Checkpointing
if [ "$GRADIENT_CHECKPOINTING" -eq 1 ]; then
    ARGS+=(--gradient_checkpointing)
fi

# Eval each epoch
if [ "$EVAL_EACH_EPOCH" -eq 1 ]; then
    ARGS+=(--eval_each_epoch)
fi

# =========================================================
# =========================================================

case "$MODE" in
    "stacked_lora")
        echo ">>> Mode: Stacked LoRA (CPT frozen + SFT trainable)"
        ARGS+=(
            --cpt_adapter_path "$CPT_ADAPTER_PATH"
            --use_lora_sft
            --sft_lora_target "$SFT_LORA_TARGET"
            --sft_lora_r "$SFT_LORA_R"
            --sft_lora_alpha "$SFT_LORA_ALPHA"
            --sft_lora_dropout "$SFT_LORA_DROPOUT"
        )
        ;;
    
    "single_lora")
        echo ">>> Mode: Single LoRA (SFT only, no CPT)"
        ARGS+=(
            --use_lora_sft
            --sft_lora_target "$SFT_LORA_TARGET"
            --sft_lora_r "$SFT_LORA_R"
            --sft_lora_alpha "$SFT_LORA_ALPHA"
            --sft_lora_dropout "$SFT_LORA_DROPOUT"
        )
        ;;
    
    "full_ft_merged")
        echo ">>> Mode: Full Fine-tuning on Merged CPT Model"
        # No additional args - uses merged model directly
        ;;
    
    "full_ft_baseline")
        echo ">>> Mode: Full Fine-tuning Baseline (original Llama)"
        # No additional args
        ;;
    
    *)
        echo "ERROR: Unknown mode '$MODE'"
        exit 1
        ;;
esac

# =========================================================
# =========================================================

echo ""
echo "=============================================="
echo "SFT (Supervised Fine-Tuning) for MatSciNLP"
echo "=============================================="
echo "Mode:           $MODE"
echo "Base Model:     $BASE_MODEL"
if [ -n "$CPT_ADAPTER_PATH" ]; then
    echo "CPT Adapter:    $CPT_ADAPTER_PATH"
fi
echo "Train Size:     $TRAIN_SIZE"
echo "Test Size:      ${TEST_SIZE:-'(remaining)'}"
echo "Epochs:         $EPOCH"
echo "Learning Rate:  $LR"
echo "Batch Size:     $MICRO_BATCH (x$GRAD_ACCUM accum)"
if [ "$MODE" == "stacked_lora" ] || [ "$MODE" == "single_lora" ]; then
    echo "SFT LoRA:       r=$SFT_LORA_R, alpha=$SFT_LORA_ALPHA, target=$SFT_LORA_TARGET"
fi
echo "Results:        (saved to model/adapter folder)"
echo "GPU:            $CUDA_DEVICE"
echo "=============================================="
echo ""

CUDA_VISIBLE_DEVICES=$CUDA_DEVICE \
python -u ./matscinlp_llama/main_llama_lora.py "${ARGS[@]}"

echo ""
echo "=============================================="
echo "SFT Complete!"
if [ -n "$CPT_ADAPTER_PATH" ]; then
    echo "Results saved to: ${CPT_ADAPTER_PATH%/final_model}/${MODE}_sft.txt"
else
    echo "Results saved to: ./temp_llama.txt (base model) or model folder"
fi
echo "=============================================="