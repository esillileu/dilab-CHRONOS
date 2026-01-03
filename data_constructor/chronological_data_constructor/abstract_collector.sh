#!/bin/bash

# 4-Hop 디렉토리들의 nodes를 순차적으로 처리하는 스크립트
BASE_DIR="/data/Top-5"
SCRIPT="abstract_collector.py"

echo "================================================"
echo "Starting Abstract Collection for Top3 datasets"
echo "================================================"
echo ""

DIRS=(
    "hop5_yeargap10_topk5"
)

# 각 디렉토리 순차 처리
for dir in "${DIRS[@]}"; do
    NODES_DIR="${BASE_DIR}/${dir}/nodes"
    
    echo "------------------------------------------------"
    echo "Processing: ${dir}"
    echo "Nodes dir: ${NODES_DIR}"
    echo "------------------------------------------------"
    
    if [ ! -d "$NODES_DIR" ]; then
        echo "⚠️  Warning: Directory not found - ${NODES_DIR}"
        echo "   Skipping..."
        echo ""
        continue
    fi
    
    # abstract_collector.py 실행
    python ${SCRIPT} --nodes_dir "${NODES_DIR}"
    
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ Successfully completed: ${dir}"
    else
        echo "❌ Error occurred (exit code: ${EXIT_CODE}): ${dir}"
    fi
    
    echo ""
done


echo "================================================"
echo "All processing completed!"
echo "================================================"