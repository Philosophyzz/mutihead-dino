#!/bin/bash
# 4-GPU分布式训练启动脚本（支持自动恢复）

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=4

# 训练配置
NUM_GPUS=4
EPOCHS=${1:-30}  # 默认30个epoch，可通过第一个参数指定
BATCH_SIZE=16
OUTPUT_DIR=./outputs/fewshot_4gpu

echo "=========================================="
echo "Starting 4-GPU Distributed Training"
echo "=========================================="
echo "GPUs: $NUM_GPUS (RTX 5880)"
echo "Target Epochs: $EPOCHS"
echo "Batch Size per GPU: $BATCH_SIZE"
echo "Total Batch Size: $((BATCH_SIZE * NUM_GPUS))"
echo "Output Directory: $OUTPUT_DIR"
echo "Checkpoint Frequency: Every 3 epochs"
echo "=========================================="

# 检查是否有checkpoint可以恢复
RESUME_CHECKPOINT=""
if [ -d "$OUTPUT_DIR/checkpoints" ]; then
    # 查找最新的checkpoint（优先final，然后best，最后是epoch）
    if [ -f "$OUTPUT_DIR/checkpoints/checkpoint_final.pth" ]; then
        LATEST_CHECKPOINT="$OUTPUT_DIR/checkpoints/checkpoint_final.pth"
    elif [ -f "$OUTPUT_DIR/checkpoints/checkpoint_best.pth" ]; then
        LATEST_CHECKPOINT="$OUTPUT_DIR/checkpoints/checkpoint_best.pth"
    else
        # 查找最新的epoch checkpoint
        LATEST_CHECKPOINT=$(ls -t $OUTPUT_DIR/checkpoints/checkpoint_epoch_*.pth 2>/dev/null | head -1)
    fi

    if [ -n "$LATEST_CHECKPOINT" ]; then
        echo ""
        echo "Found existing checkpoint: $LATEST_CHECKPOINT"
        read -p "Resume from this checkpoint? [Y/n]: " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]] || [[ -z $REPLY ]]; then
            RESUME_CHECKPOINT="--resume $LATEST_CHECKPOINT"
            echo "✓ Will resume training from checkpoint"
        else
            echo "✓ Starting fresh training"
        fi
    fi
fi

echo "=========================================="
echo ""

# 使用torch.distributed.launch启动分布式训练
python -m torch.distributed.launch \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    train.py \
    --model_type fewshot \
    --backbone resnet50 \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr 1e-4 \
    --weight_decay 1e-4 \
    --image_size 384 384 \
    --num_workers 4 \
    --output_dir $OUTPUT_DIR \
    $RESUME_CHECKPOINT

echo ""
echo "=========================================="
echo "Training completed!"
echo "=========================================="
echo "Checkpoints saved to: $OUTPUT_DIR/checkpoints/"
echo "Loss curves saved to: $OUTPUT_DIR/visualizations/"
echo "TensorBoard logs: $OUTPUT_DIR/logs/"
echo ""
echo "To view TensorBoard:"
echo "  tensorboard --logdir $OUTPUT_DIR/logs"
echo ""
echo "To run inference:"
echo "  python inference.py --checkpoint $OUTPUT_DIR/checkpoints/checkpoint_best.pth"
echo "=========================================="
