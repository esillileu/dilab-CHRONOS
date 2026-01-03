#!/bin/bash
# Llama-3.2-1B preprocessing pipeline (seq_len=1024)
set -euo pipefail

# ==============================================================================
# [EDIT HERE] paths & settings
# ==============================================================================
SOURCE_ROOT="./datasets"
DATASET_NAME="Top-5/hop5_yeargap10_topk5"
NUM_HOPS=5


# input JSONL directory (expects hop_0_abstract.jsonl .. hop_{NUM_HOPS-1}_abstract.jsonl)
# INPUT_JSONL_DIR="${SOURCE_ROOT}/${DATASET_NAME}/title_abstract"         # extract_corpus_abstract.py - input_file_name = f"hop_{i}_enriched.jsonl"
INPUT_JSONL_DIR="${SOURCE_ROOT}/${DATASET_NAME}/abstract"             # extract_corpus_abstract.py - input_file_name = f"hop_{i}_abstract.jsonl"

# output root
RAW_DATA_ROOT="${SOURCE_ROOT}/preprocessed_llama_seq1024/${DATASET_NAME}"

# tokenizer/model id or local path
TOKENIZER_NAME_OR_PATH="meta-llama/Llama-3.2-1B"

# sequence length
SEQ_LEN=1024

# (optional) char mapping file for normalization. Leave empty to disable.
MAPPINGS_FILE=""

# sharding (0 = single train_data.pkl; >0 = shard size in blocks)
SHARD_SIZE=0

# ==============================================================================
# script locations (adjust if you place them elsewhere)
# ==============================================================================
SCRIPT_EXTRACT="./pretraining_llama/extract_corpus_abstract_v2.py"
SCRIPT_NORM="./pretraining_llama/llama_normalize_corpus.py"
SCRIPT_TOKENIZE="./pretraining_llama/llama_tokenize_chunk.py"

# ==============================================================================
echo "====================================================================="
echo "Pipeline Start (Llama): ${DATASET_NAME}"
echo "Source: ${INPUT_JSONL_DIR}"
echo "Target: ${RAW_DATA_ROOT}"
echo "Tokenizer: ${TOKENIZER_NAME_OR_PATH}"
echo "SEQ_LEN: ${SEQ_LEN}"
echo "====================================================================="

mkdir -p "${RAW_DATA_ROOT}"

# ------------------------------------------------------------------------------
# Step 1: JSONL -> raw text (selected_corpus_{i}.txt)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 1/3] Extracting corpus..."
python -u "${SCRIPT_EXTRACT}" \
  --input_dir "${INPUT_JSONL_DIR}" \
  --output_dir "${RAW_DATA_ROOT}" \
  --num_hops "${NUM_HOPS}" \
  --sep " "

echo ">> Extraction Done."

# ------------------------------------------------------------------------------
# Step 2 & 3: Normalize + Llama tokenize/chunk (per hop)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2/3] Normalization & Tokenization (per hop)..."

for i in $(seq 1 "${NUM_HOPS}"); do
  echo "---------------------------------------------------------------------"
  echo "Processing Hop ${i} / ${NUM_HOPS} ..."

  RAW_TXT_FILE="${RAW_DATA_ROOT}/selected_corpus_${i}.txt"
  NORM_TXT_FILE="${RAW_DATA_ROOT}/selected_normed_llama_${i}.txt"
  FINAL_OUTPUT_DIR="${RAW_DATA_ROOT}/${i}"
  mkdir -p "${FINAL_OUTPUT_DIR}"

  echo "  > [Step 2] Normalizing: ${RAW_TXT_FILE}"
  python -u "${SCRIPT_NORM}" \
    --input_file "${RAW_TXT_FILE}" \
    --output_file "${NORM_TXT_FILE}" \
    ${MAPPINGS_FILE:+--mappings_file "${MAPPINGS_FILE}"} \
    --min_chars 1

  echo "  > [Step 3] Tokenize+Chunk (seq_len=${SEQ_LEN}) -> ${FINAL_OUTPUT_DIR}/train_data.pkl"
  python -u "${SCRIPT_TOKENIZE}" \
    --input_file "${NORM_TXT_FILE}" \
    --output_folder "${FINAL_OUTPUT_DIR}" \
    --tokenizer_name_or_path "${TOKENIZER_NAME_OR_PATH}" \
    --seq_len "${SEQ_LEN}" \
    --bos_mode "start" \
    --eos_between_lines \
    --drop_remainder \
    --shard_size "${SHARD_SIZE}" \
    --save_stats

done

echo "====================================================================="
echo "Pipeline Completed Successfully!"
echo "Final training data is ready at: ${RAW_DATA_ROOT}/{1..${NUM_HOPS}}/train_data.pkl"
echo "====================================================================="
