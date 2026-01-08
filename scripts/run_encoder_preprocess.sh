#!/bin/bash

# ==============================================================================
# ==============================================================================

SOURCE_ROOT="./datasets"
DATASET_NAME="Top-5/hop5_yeargap10_topk5"
NUM_HOPS=5

SCRIPT_EXTRACT="./pretraining/extract_corpus_abstract.py"
INPUT_JSONL_DIR="${SOURCE_ROOT}/${DATASET_NAME}/abstract"

RAW_DATA_ROOT="${SOURCE_ROOT}/preprocessed/${DATASET_NAME}"

ENTITY_DICT_PATH="./raw_data/triplet_chem_dict_mat2vec_matscivec_keywords_embedding_50_similarity_0.4.pkl"

GPU_ID=3

SCRIPT_NORM="./pretraining/normalize_corpus.py"
SCRIPT_SPLIT="./mat2vec/chem_token_split.py"

# ==============================================================================
# ==============================================================================
set -e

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
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2 & 3] Processing Normalization and Entity Injection..."

for i in $(seq 1 "${NUM_HOPS}"); do
    echo "---------------------------------------------------------------------"
    echo "Processing Hop ${i} / ${NUM_HOPS} ..."
    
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
