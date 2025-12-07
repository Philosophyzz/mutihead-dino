#!/bin/bash
set -euo pipefail

# 启动 Few-shot 异常检测模型训练（4-GPU DDP）

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 强制离线模式，避免联网检查模型更新（模型已缓存）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 训练参数
DATA_ROOT="./data"
TRAIN_META="./train_meta.json"
OUTPUT_DIR="./outputs/fewshot_training"
SAVE_INTERVAL=3

# 模型参数
BACKBONE="vit_large_patch14_dinov2.lvd142m"
IMG_SIZE=448
BATCH_SIZE=6
NUM_PROTOTYPES=10
HIDDEN_DIM=512

# 训练超参数（DINOv2 微调）
EPOCHS=30
LR=5e-6
WARMUP_EPOCHS=3
UNFREEZE_EPOCH=-1  # 不使用冻结，直接全模型微调

# 损失权重
LAMBDA_SEG=1.0
LAMBDA_IMG=1.0
LAMBDA_PROTO=0.5

echo "Starting training..."
echo "Output directory: $OUTPUT_DIR"

python3 train_fewshot.py \
    --data_root $DATA_ROOT \
    --train_meta $TRAIN_META \
    --output_dir $OUTPUT_DIR \
    --backbone $BACKBONE \
    --pretrained \
    --num_prototypes $NUM_PROTOTYPES \
    --img_size $IMG_SIZE \
    --hidden_dim $HIDDEN_DIM \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --warmup_epochs $WARMUP_EPOCHS \
    --lambda_seg $LAMBDA_SEG \
    --lambda_img $LAMBDA_IMG \
    --lambda_proto $LAMBDA_PROTO \
    --num_workers 8 \
    --save_interval $SAVE_INTERVAL \
    --world_size 4

echo "Training completed successfully."
