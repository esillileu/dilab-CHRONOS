#!/bin/bash

# ============================================================================
# ============================================================================

export CUDA_VISIBLE_DEVICES=0

export HF_TOKEN="TOKEN"

# # [Case 1] Base Model
# MODEL_PATH="meta-llama/Llama-3.2-1B"
# MODEL_NAME="llama-3.2-1b-base"

# [Case 2] CPT Model
MODEL_PATH="CPT_model/final_model"
MODEL_NAME="llama-3.2-1b-cpt-ours32-64"

DATA_PATH="mascqa_complete.json"
OUTPUT_FILE="mascqa_results.txt"

# ============================================================================
# ============================================================================

echo "======================================================================"
echo "MaScQA  "
echo "======================================================================"
echo ": ${MODEL_NAME}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo ": ${OUTPUT_FILE}"
echo "======================================================================"
echo ""

echo "[1/2] Chain-of-Thought  ..."
python evaluate_mascqa.py \
    --model "${MODEL_PATH}" \
    --data "${DATA_PATH}" \
    --prompt_type cot \
    --output "${OUTPUT_FILE}" \
    --max_tokens 1024

echo ""
echo "✅ CoT !"
echo ""

echo "[2/2] Zero-shot  ..."
python evaluate_mascqa.py \
    --model "${MODEL_PATH}" \
    --data "${DATA_PATH}" \
    --prompt_type zero_shot \
    --output "${OUTPUT_FILE}"

echo ""
echo "✅ Zero-shot !"
echo ""

# ============================================================================
# ============================================================================

echo "======================================================================"
echo " !"
echo "======================================================================"
echo " : ${OUTPUT_FILE}"
echo ""
echo "  :"
echo "----------------------------------------------------------------------"
tail -n 30 "${OUTPUT_FILE}"
echo "======================================================================"