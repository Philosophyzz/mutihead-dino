#!/bin/bash
set -euo pipefail

# 运行 Few-shot 推理（与工作目录无关）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 模型 checkpoint（使用最佳模型，默认 training 脚本会生成）
CHECKPOINT="${SCRIPT_DIR}/outputs/fewshot_training/checkpoints/best_model.pth"

# 数据参数
DATA_ROOT="${SCRIPT_DIR}/subset_data"
TEST_META="${DATA_ROOT}/meta.json"
OUTPUT_DIR="${SCRIPT_DIR}/outputs/fewshot_inference"

# 模型参数
BACKBONE="vit_large_patch14_dinov2.lvd142m"
IMG_SIZE=448
NUM_PROTOTYPES=10
HIDDEN_DIM=512

# 推理参数
MAX_SHOTS=8
PROTO_METHOD="kmeans"  # or "mean"
N_CLUSTERS=4
FUSION_WEIGHT=0.8
PIXEL_THRESH=0.30

echo "Starting inference..."
echo "Checkpoint: $CHECKPOINT"
echo "Output directory: $OUTPUT_DIR"

python3 inference_fewshot.py \
    --checkpoint $CHECKPOINT \
    --backbone $BACKBONE \
    --num_prototypes $NUM_PROTOTYPES \
    --img_size $IMG_SIZE \
    --hidden_dim $HIDDEN_DIM \
    --data_root $DATA_ROOT \
    --test_meta $TEST_META \
    --max_shots $MAX_SHOTS \
    --proto_method $PROTO_METHOD \
    --n_clusters $N_CLUSTERS \
    --fusion_weight $FUSION_WEIGHT \
    --pixel_thresh $PIXEL_THRESH \
    --batch_size 1 \
    --num_workers 4 \
    --output_dir $OUTPUT_DIR

echo "Inference completed!"
