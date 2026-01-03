#!/bin/bash
# MaScQA 평가 실행 스크립트

# ============================================================================
# 설정
# ============================================================================

# GPU 설정
export CUDA_VISIBLE_DEVICES=0

# HuggingFace Token (Base model 사용시)
export HF_TOKEN="TOKEN"

# 모델 경로 (아래 중 하나 선택)
# # [Case 1] Base Model
# MODEL_PATH="meta-llama/Llama-3.2-1B"
# MODEL_NAME="llama-3.2-1b-base"

# [Case 2] CPT Model
MODEL_PATH="CPT_model/final_model"
MODEL_NAME="llama-3.2-1b-cpt-ours32-64"

# 데이터 및 출력 경로
DATA_PATH="mascqa_complete.json"
OUTPUT_FILE="mascqa_results.txt"

# ============================================================================
# 평가 실행
# ============================================================================

echo "======================================================================"
echo "MaScQA 평가 시작"
echo "======================================================================"
echo "모델: ${MODEL_NAME}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "출력: ${OUTPUT_FILE}"
echo "======================================================================"
echo ""


# CoT 평가
echo "[1/2] Chain-of-Thought 평가 시작..."
python evaluate_mascqa.py \
    --model "${MODEL_PATH}" \
    --data "${DATA_PATH}" \
    --prompt_type cot \
    --output "${OUTPUT_FILE}" \
    --max_tokens 1024

echo ""
echo "✅ CoT 완료!"
echo ""

# Zero-shot 평가
echo "[2/2] Zero-shot 평가 시작..."
python evaluate_mascqa.py \
    --model "${MODEL_PATH}" \
    --data "${DATA_PATH}" \
    --prompt_type zero_shot \
    --output "${OUTPUT_FILE}"

echo ""
echo "✅ Zero-shot 완료!"
echo ""


# ============================================================================
# 결과 요약
# ============================================================================

echo "======================================================================"
echo "평가 완료!"
echo "======================================================================"
echo "결과 파일: ${OUTPUT_FILE}"
echo ""
echo "최근 결과 확인:"
echo "----------------------------------------------------------------------"
tail -n 30 "${OUTPUT_FILE}"
echo "======================================================================"