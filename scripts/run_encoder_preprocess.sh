#!/bin/bash

# ==============================================================================
# [설정] 환경 변수 및 경로 지정 (이 부분만 수정하면 됩니다)
# ==============================================================================

# 1. 데이터셋 이름 (생성될 폴더명)
SOURCE_ROOT="./datasets"
DATASET_NAME="Top-5/hop5_yeargap10_topk5"
NUM_HOPS=5

# 2. 원본 JSONL 데이터 위치 (Source)
SCRIPT_EXTRACT="./pretraining/extract_corpus_abstract.py"
INPUT_JSONL_DIR="${SOURCE_ROOT}/${DATASET_NAME}/abstract"


# 3. 작업 디렉토리 (Raw Data가 저장될 루트)
RAW_DATA_ROOT="${SOURCE_ROOT}/preprocessed/${DATASET_NAME}"


# 4. 엔티티 사전 파일 경로 (Step 3 필수)
ENTITY_DICT_PATH="./raw_data/triplet_chem_dict_mat2vec_matscivec_keywords_embedding_50_similarity_0.4.pkl"

# 5. 실행 옵션
GPU_ID=3                  # 사용할 GPU ID

# 6. Python 스크립트 위치
SCRIPT_NORM="./pretraining/normalize_corpus.py"
SCRIPT_SPLIT="./mat2vec/chem_token_split.py"

# ==============================================================================
# [실행] 파이프라인 시작
# ==============================================================================
set -e # 에러 발생 시 즉시 중단

echo "====================================================================="
echo "Pipeline Start: ${DATASET_NAME}"
echo "Source: ${INPUT_JSONL_DIR}"
echo "Target: ${RAW_DATA_ROOT}"
echo "====================================================================="

# ------------------------------------------------------------------------------
# Step 1: Corpus Extraction (JSONL -> Raw Text)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 1/3] Extracting Corpus from JSONL..."

python -u "${SCRIPT_EXTRACT}" \
    --input_dir "${INPUT_JSONL_DIR}" \
    --output_dir "${RAW_DATA_ROOT}" \
    --num_hops "${NUM_HOPS}"

echo ">> Extraction Done."

# ------------------------------------------------------------------------------
# Step 2 & 3 Loop: Normalization & Token Splitting (Hop 별 반복)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2 & 3] Processing Normalization and Entity Injection..."

for i in $(seq 1 "${NUM_HOPS}"); do
    echo "---------------------------------------------------------------------"
    echo "Processing Hop ${i} / ${NUM_HOPS} ..."
    
    # 경로 변수 정의
    RAW_TXT_FILE="${RAW_DATA_ROOT}/selected_corpus_${i}.txt"
    NORM_TXT_FILE="${RAW_DATA_ROOT}/selected_normed_sampled_y5_${i}.txt"
    NORM_PKL_FILE="${RAW_DATA_ROOT}/selected_normed_sampled_y5_${i}.pkl"
    FINAL_OUTPUT_DIR="${RAW_DATA_ROOT}/${i}"

    # [Step 2] Normalize Corpus
    # Raw Text -> (Normalization & Sampling) -> Intermediate Pickle
    echo "  > [Step 2] Normalizing: selected_corpus_${i}.txt"
    python "${SCRIPT_NORM}" \
        --train_file "${RAW_TXT_FILE}" \
        --output_train_norm_file "${NORM_TXT_FILE}" \
        --output_train_pkl_file "${NORM_PKL_FILE}"

    # [Step 3] Token Splitting (Entity Injection)
    # Intermediate Pickle -> (Match Entity Dict) -> Final train_data.pkl (with concept_positions)
    echo "  > [Step 3] Splitting & Injecting Entities -> Output: ${FINAL_OUTPUT_DIR}"
    
    # 출력 폴더 생성 (예: ./raw_data/hop5.../1/)
    mkdir -p "${FINAL_OUTPUT_DIR}"

    CUDA_VISIBLE_DEVICES=${GPU_ID} python -u "${SCRIPT_SPLIT}" \
        --preprocessed_data_path "${NORM_PKL_FILE}" \
        --entity_path "${ENTITY_DICT_PATH}" \
        --output_folder_path "${FINAL_OUTPUT_DIR}"

done

echo "====================================================================="
echo "Pipeline Completed Successfully!"
echo "Final training data is ready at: ${RAW_DATA_ROOT}/{1..${NUM_HOPS}}/train_data.pkl"
echo "====================================================================="

