#!/bin/bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

# =========================================================
# 1. 사용자 설정
# =========================================================

CUDA_DEVICE=0

# [HuggingFace Token - Base 모델 다운로드용]
export HF_TOKEN="TOKEN"

# =========================================================
# 2. 실험 모드 선택 (하나만 활성화)
# =========================================================

# ─────────────────────────────────────────────────────────
# [Mode 1] Stacked LoRA (권장 - CHRONOS 효과 분석용)
#   - CPT LoRA: frozen (도메인 지식 보존)
#   - SFT LoRA: trainable (태스크 적응)
# ─────────────────────────────────────────────────────────
MODE="stacked_lora"
BASE_MODEL="meta-llama/Llama-3.2-1B"
CPT_ADAPTER_PATH="./pretraining_llama/save_models/CPT_DIR/final_model"


# # ─────────────────────────────────────────────────────────
# # [Mode 2] Single LoRA (CPT 없이 SFT만 LoRA)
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
# # [Mode 4] Full Fine-tuning Baseline (원본 Llama)
# # ─────────────────────────────────────────────────────────
# MODE="full_ft_baseline"
# BASE_MODEL="meta-llama/Llama-3.2-1B"
# CPT_ADAPTER_PATH=""

# =========================================================
# 3. 학습 하이퍼파라미터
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

# [Data Split - 고정 분할]
TRAIN_SIZE=0.01         # 전체의 20%를 train으로
TEST_SIZE=""            # TEST_SIZE="" 로 설정하면 train 외 전체를 test로 사용
# TEST_SIZE=0.2         # 전체의 20%를 test로 (나머지 60%는 unused)


# =========================================================
# 4. SFT LoRA 설정
# =========================================================

SFT_LORA_TARGET="attn"    # "attn" (기본) or "attn_mlp"
SFT_LORA_R=32
SFT_LORA_ALPHA=64
SFT_LORA_DROPOUT=0.1

# =========================================================
# 5. 기능 스위치
# =========================================================

USE_FLASH_ATTN=1          # 1: 활성화, 0: 비활성화
GRADIENT_CHECKPOINTING=1  # 1: 활성화 (메모리 절약)
EVAL_EACH_EPOCH=0         # 1: 매 에폭 평가, 0: 마지막만

# =========================================================
# 6. 인자 구성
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

# Test size 설정 (비어있지 않으면 추가)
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
# 7. 모드별 설정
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
# 8. 실행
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
    echo "Results saved to: ./temp_sy_llama.txt (base model) or model folder"
fi
echo "=============================================="