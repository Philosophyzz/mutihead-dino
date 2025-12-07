"""
训练 Few-shot 异常检测模型
支持 4-GPU DDP 训练
"""

import os
import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.model import FewShotAnomalyModel, AnomalyLoss
from core.dataset import RealIADDataset


def setup_ddp(rank, world_size):
    """初始化 DDP"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp():
    """清理 DDP"""
    dist.destroy_process_group()


def get_lr_scheduler(optimizer, num_epochs, warmup_epochs=5):
    """创建学习率调度器：Warmup + Cosine Decay"""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def plot_history(train_history, output_dir):
    """绘制训练/验证损失曲线"""
    if not train_history:
        return

    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    epochs = [h['epoch'] + 1 for h in train_history]
    train_loss = [h['train_loss'] for h in train_history]
    val_loss = [h['val_loss'] for h in train_history]

    # 总损失曲线
    plt.figure()
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, val_loss, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / 'loss_curve.png', dpi=150)
    plt.close()

    # 各分支损失曲线（若存在）
    loss_keys = train_history[0].get('train_loss_dict', {}).keys()
    for key in loss_keys:
        train_vals = [h['train_loss_dict'].get(key) for h in train_history]
        val_vals = [h['val_loss_dict'].get(key) for h in train_history]
        if any(v is None for v in train_vals) or any(v is None for v in val_vals):
            continue
        plt.figure()
        plt.plot(epochs, train_vals, label=f'Train {key}')
        plt.plot(epochs, val_vals, label=f'Val {key}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{key} Loss')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / f'{key}_loss_curve.png', dpi=150)
        plt.close()


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, rank, epoch):
    """训练一个 epoch"""
    model.train()

    if rank == 0:
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    else:
        pbar = dataloader

    total_loss = 0
    loss_dict_sum = {}

    for batch in pbar:
        # 加载数据
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        anomalies = batch['anomaly'].to(device)

        # 前向传播（使用混合精度）
        with autocast('cuda'):
            outputs = model(images)
            targets = {'mask': masks, 'anomaly': anomalies}
            loss, loss_dict = criterion(outputs, targets)

        # 反向传播
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 累积损失
        total_loss += loss.item()
        for key, value in loss_dict.items():
            loss_dict_sum[key] = loss_dict_sum.get(key, 0) + value

        if rank == 0:
            pbar.set_postfix(loss=loss.item())

    # 计算平均损失
    avg_loss = total_loss / len(dataloader)
    avg_loss_dict = {k: v / len(dataloader) for k, v in loss_dict_sum.items()}

    return avg_loss, avg_loss_dict


def validate(model, dataloader, criterion, device, rank):
    """验证"""
    model.eval()

    if rank == 0:
        pbar = tqdm(dataloader, desc="Validation")
    else:
        pbar = dataloader

    total_loss = 0
    loss_dict_sum = {}

    with torch.no_grad():
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            anomalies = batch['anomaly'].to(device)

            outputs = model(images)
            targets = {'mask': masks, 'anomaly': anomalies}
            loss, loss_dict = criterion(outputs, targets)

            total_loss += loss.item()
            for key, value in loss_dict.items():
                loss_dict_sum[key] = loss_dict_sum.get(key, 0) + value

    avg_loss = total_loss / len(dataloader)
    avg_loss_dict = {k: v / len(dataloader) for k, v in loss_dict_sum.items()}

    return avg_loss, avg_loss_dict


def main(rank, world_size, args):
    """主训练函数"""
    # 初始化 DDP
    setup_ddp(rank, world_size)
    device = torch.device(f'cuda:{rank}')

    # 创建输出目录
    if rank == 0:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = output_dir / 'checkpoints'
        ckpt_dir.mkdir(exist_ok=True)

    # 创建数据集
    train_dataset = RealIADDataset(
        meta_file=args.train_meta,
        data_root=args.data_root,
        split='train',
        img_size=args.img_size,
        augment=True
    )

    val_dataset = RealIADDataset(
        meta_file=args.train_meta,
        data_root=args.data_root,
        split='val',
        img_size=args.img_size,
        augment=False
    )

    # 创建 Sampler
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True
    )

    if rank == 0:
        print(f"Train dataset: {len(train_dataset)} samples")
        print(f"Val dataset: {len(val_dataset)} samples")

    # 创建模型
    model = FewShotAnomalyModel(
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        num_prototypes=args.num_prototypes,
        img_size=args.img_size,
        hidden_dim=args.hidden_dim
    ).to(device)

    # DDP 包装
    # broadcast_buffers=False: 避免 BatchNorm 的 buffer 同步导致的 grad strides 警告
    model = DDP(
        model,
        device_ids=[rank],
        # 在真实数据上仍可能出现未使用参数（动态分支/数据缺失），开启检测以避免 reducer 错误
        find_unused_parameters=True,
        broadcast_buffers=False  # 减少 BatchNorm 相关警告
    )

    # 创建优化器
    # 分段学习率：backbone 使用较小的学习率
    if args.freeze_backbone:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        # 分段学习率
        backbone_params = list(model.module.backbone.parameters())
        head_params = (
            list(model.module.seg_head.parameters()) +
            list(model.module.proto_head.parameters()) +
            list(model.module.image_head.parameters())
        )

        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': args.lr * 0.1},
            {'params': head_params, 'lr': args.lr}
        ], weight_decay=args.weight_decay)

    # 学习率调度器
    scheduler = get_lr_scheduler(optimizer, args.epochs, warmup_epochs=args.warmup_epochs)

    # 损失函数
    criterion = AnomalyLoss(
        lambda_seg=args.lambda_seg,
        lambda_img=args.lambda_img,
        lambda_proto=args.lambda_proto
    )

    # 混合精度训练
    scaler = GradScaler('cuda')

    # 训练循环
    best_val_loss = float('inf')
    train_history = []

    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)

        # 训练
        train_loss, train_loss_dict = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, rank, epoch
        )

        # 验证
        val_loss, val_loss_dict = validate(
            model, val_loader, criterion, device, rank
        )

        # 更新学习率
        scheduler.step()

        if rank == 0:
            print(f"\nEpoch {epoch}/{args.epochs}")
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Train: {train_loss_dict}")
            print(f"Val: {val_loss_dict}")
            print(f"LR: {optimizer.param_groups[0]['lr']:.6f}\n")

            # 保存历史
            train_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_loss_dict': train_loss_dict,
                'val_loss_dict': val_loss_dict
            })

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt_path = output_dir / 'checkpoints' / 'best_model.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss
                }, ckpt_path)
                print(f"Best model saved: {ckpt_path}")

            # 定期保存 checkpoint
            if (epoch + 1) % args.save_interval == 0:
                ckpt_path = output_dir / 'checkpoints' / f'epoch_{epoch}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss
                }, ckpt_path)

        # 解冻 backbone（在第 N 个 epoch 后）
        if args.freeze_backbone and epoch == args.unfreeze_epoch:
            if rank == 0:
                print(f"\n>>> Unfreezing backbone at epoch {epoch} <<<\n")
            model.module.unfreeze_backbone()

            # 重新创建优化器
            backbone_params = list(model.module.backbone.parameters())
            head_params = (
                list(model.module.seg_head.parameters()) +
                list(model.module.proto_head.parameters()) +
                list(model.module.image_head.parameters())
            )

            optimizer = torch.optim.AdamW([
                {'params': backbone_params, 'lr': args.lr * 0.1},
                {'params': head_params, 'lr': args.lr}
            ], weight_decay=args.weight_decay)

            scheduler = get_lr_scheduler(optimizer, args.epochs - epoch, warmup_epochs=0)

    # 保存训练历史
    if rank == 0:
        history_path = output_dir / 'train_history.json'
        with open(history_path, 'w') as f:
            json.dump(train_history, f, indent=2)
        print(f"Training history saved: {history_path}")

        # 绘制损失曲线
        plot_history(train_history, output_dir)

    cleanup_ddp()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # 数据参数
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--train_meta', type=str, default='./train_meta.json')
    parser.add_argument('--output_dir', type=str, default='./outputs/fewshot_training')

    # 模型参数
    parser.add_argument('--backbone', type=str, default='vit_large_patch14_dinov2.lvd142m')
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--freeze_backbone', action='store_true', default=False)
    parser.add_argument('--unfreeze_epoch', type=int, default=-1)
    parser.add_argument('--num_prototypes', type=int, default=10)
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--hidden_dim', type=int, default=512)

    # 训练参数
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_epochs', type=int, default=5)

    # 损失权重
    parser.add_argument('--lambda_seg', type=float, default=1.0)
    parser.add_argument('--lambda_img', type=float, default=1.0)
    parser.add_argument('--lambda_proto', type=float, default=0.5)

    # 其他
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_interval', type=int, default=3)
    parser.add_argument('--world_size', type=int, default=4)

    args = parser.parse_args()

    # 启动 DDP 训练
    import torch.multiprocessing as mp
    mp.spawn(main, args=(args.world_size, args), nprocs=args.world_size, join=True)
