#!/bin/bash

# 评估推理结果

RESULTS="./outputs/fewshot_inference/inference_results.json"
DATA_ROOT="./data"
OUTPUT_DIR="./outputs/fewshot_inference"

echo "Evaluating results..."
echo "Results file: $RESULTS"
echo "Data root: $DATA_ROOT"

python3 evaluate_fewshot_fast.py \
    --results $RESULTS \
    --data_root $DATA_ROOT \
    --output_dir $OUTPUT_DIR

echo "Evaluation completed!"
