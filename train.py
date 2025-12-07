#!/usr/bin/env python3
"""
Few-shot异常检测训练脚本 - 支持4卡RTX 5880分布式训练

方法简介:
=========
本框架基于Few-shot Learning和原型网络(Prototypical Networks)实现工业异常检测。

核心思路:
1. **预训练阶段**: 使用所有训练数据(OK+NG样本，包含mask标注)训练特征提取器和分割网络
   - 特征提取: ResNet50提取多尺度特征(layer1-4)
   - 分割网络: FPN架构融合多尺度特征，生成精确的异常mask
   - 监督信号: NG样本的GT mask进行BCE+Dice Loss监督

2. **Few-shot推理**: 给定少量support samples(OK+NG各几个)
   - 原型计算: 为OK和NG类别分别计算特征原型(特征均值)
   - 距离度量: query样本与原型的欧氏距离决定分类
   - Mask生成: 分割网络生成异常区域mask

3. **损失函数**:
   - 分类损失: CrossEntropy Loss (原型网络)
   - 分割损失: BCE Loss + Dice Loss (只对NG样本)
   - 总损失: L_total = L_cls + L_seg

4. **训练策略**:
   - 4卡分布式训练(DDP): 数据并行，加速训练
   - 混合精度训练(AMP): 节省显存，提升速度
   - 学习率调度: Cosine Annealing
   - 梯度裁剪: 防止梯度爆炸

技术优势:
- ✓ 充分利用NG样本的mask监督(直接学习异常模式)
- ✓ FPN多尺度融合提升分割精度
- ✓ 原型网络支持few-shot快速适应
- ✓ 4卡并行训练，10 epoch约30分钟完成
"""

import os
import re
import sys
import argparse
import json
from pathlib import Path
import time
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))

from models.fewshot_model import build_fewshot_model
from models.zeroshot_model import build_zeroshot_model
from datasets.dataset import AnomalyDataset, collate_fn
from torch.utils.data import DataLoader


def setup_distributed():
    """设置分布式训练环境"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = -1
        world_size = 1
        local_rank = -1
    
    return rank, world_size, local_rank


class Trainer:
    """4卡分布式训练器"""

    def __init__(self, config: dict, local_rank: int = -1):
        self.config = config
        self.local_rank = local_rank
        self.global_step = 0

        # 分布式设置
        self.is_distributed = local_rank != -1
        if self.is_distributed:
            dist.init_process_group(backend='nccl')
            torch.cuda.set_device(local_rank)
            self.device = torch.device(f'cuda:{local_rank}')
            self.world_size = dist.get_world_size()
            self.is_main_process = (local_rank == 0)
        else:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            self.world_size = 1
            self.is_main_process = True

        # 创建checkpoints目录
        self.checkpoint_dir = Path(config['output_dir']) / 'checkpoints'
        if self.is_main_process:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (Path(config['output_dir']) / 'visualizations').mkdir(parents=True, exist_ok=True)

        # GPU信息
        if self.is_main_process:
            if torch.cuda.is_available():
                print(f"{'='*60}")
                print(f"  4-GPU Distributed Training Setup")
                print(f"{'='*60}")
                n_gpus = torch.cuda.device_count()
                print(f"✓ Available GPUs: {n_gpus}")
                for i in range(min(n_gpus, 4)):
                    props = torch.cuda.get_device_properties(i)
                    print(f"  GPU {i}: {props.name}")
                    print(f"    Memory: {props.total_memory / 1e9:.2f} GB")
                print(f"  CUDA: {torch.version.cuda}")
                if self.is_distributed:
                    print(f"  DDP: {self.world_size} processes")
                print(f"{'='*60}\n")

        # TensorBoard
        if self.is_main_process:
            self.writer = SummaryWriter(Path(config['output_dir']) / 'logs')

        # 混合精度
        self.use_amp = config.get('use_amp', True)
        if self.use_amp:
            self.scaler = GradScaler('cuda')
            if self.is_main_process:
                print(f"✓ Mixed Precision Training: Enabled")

        # 训练统计
        self.train_losses = []
        self.cls_losses = []
        self.seg_losses = []
        self.val_accuracies = []
        self.val_f1_scores = []
        self.epoch_times = []
        self.best_epoch = 0  # 记录最佳epoch
        self.best_val_metric = 0.0  # 记录最佳验证指标 (accuracy或f1)
        self.selection_results = None  # 训练结束后的模型选择结果

        # 构建模型
        if self.is_main_process:
            print(f"\n{'='*60}")
            print(f"  Building {config['model_type'].upper()} Model")
            print(f"{'='*60}")

        if config['model_type'] == 'fewshot':
            self.model = build_fewshot_model(config).to(self.device)
        elif config['model_type'] == 'zeroshot':
            self.model = build_zeroshot_model(config).to(self.device)

        if self.is_main_process:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"✓ Parameters:")
            print(f"  Total: {total_params/1e6:.2f}M")
            print(f"  Trainable: {trainable_params/1e6:.2f}M")

        # DDP包装
        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True
            )

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )

        # 学习率调度
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['epochs'],
            eta_min=config['learning_rate'] * 0.01
        )

        # 加载数据
        self._setup_data()

        # 验证器 (仅主进程使用)
        self.validator = None
        if self.is_main_process and config.get('use_validation', True):
            from utils.validator import CrossValidationValidator
            k_folds = config.get('k_folds', 5)
            self.validator = CrossValidationValidator(self.model, config, self.device, self.is_distributed, k_folds)
            if self.is_main_process:
                print(f"✓ Validation: Enabled ({k_folds}-Fold Cross-Validation on training set)")
                print(f"  Total training samples: {len(self.validator.train_samples)}")

    def _setup_data(self):
        """设置数据加载器"""
        config = self.config

        train_dataset = AnomalyDataset(
            data_root=config['data_root'],
            class_names=config['class_names'],
            mode='train',
            meta_path=config['meta_path'],
            image_size=tuple(config['image_size']),
            augment=True
        )

        test_dataset = AnomalyDataset(
            data_root=config['data_root'],
            class_names=config['class_names'],
            mode='test',
            meta_path=config['meta_path'],
            image_size=tuple(config['image_size']),
            augment=False
        )

        # 分布式采样
        if self.is_distributed:
            train_sampler = DistributedSampler(train_dataset, shuffle=True)
            test_sampler = DistributedSampler(test_dataset, shuffle=False)
        else:
            train_sampler = None
            test_sampler = None

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config['batch_size'],
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            num_workers=config['num_workers'],
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn
        )

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=config['batch_size'],
            sampler=test_sampler,
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=True,
            collate_fn=collate_fn
        )

        if self.is_main_process:
            print(f"\n✓ Data Loaded:")
            print(f"  Train: {len(train_dataset)} samples")
            print(f"  Test: {len(test_dataset)} samples")
            print(f"  Batches/GPU: {len(self.train_loader)}")

    def train_epoch(self, epoch: int):
        """训练一个epoch"""
        self.model.train()
        start_time = time.time()

        total_loss = 0
        cls_loss_sum = 0
        seg_loss_sum = 0
        batch_count = 0

        if self.is_main_process:
            pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.config["epochs"]}')
        else:
            pbar = self.train_loader

        for batch_idx, batch in enumerate(pbar):
            images = batch['images'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)
            masks = batch['masks'].to(self.device, non_blocking=True)

            # 获取实际模型(处理DDP)
            model = self.model.module if self.is_distributed else self.model

            # 混合精度训练
            if self.use_amp:
                with autocast('cuda'):
                    outputs = model.forward_train(images, labels, masks)
                    loss = outputs['losses']['total_loss']

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = model.forward_train(images, labels, masks)
                loss = outputs['losses']['total_loss']
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            # 统计
            losses = outputs['losses']
            total_loss += loss.item()
            if 'cls_loss' in losses:
                cls_loss_sum += losses['cls_loss'].item()
            if 'seg_loss' in losses:
                seg_loss_sum += losses['seg_loss'].item()
            batch_count += 1
            self.global_step += 1

            # 更新进度条
            if self.is_main_process:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg': f'{total_loss/batch_count:.4f}',
                    'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
                })

                # TensorBoard
                self.writer.add_scalar('train/batch_loss', loss.item(), self.global_step)
                if 'cls_loss' in losses:
                    self.writer.add_scalar('train/cls_loss', losses['cls_loss'].item(), self.global_step)
                if 'seg_loss' in losses:
                    self.writer.add_scalar('train/seg_loss', losses['seg_loss'].item(), self.global_step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)

        # Epoch统计
        avg_loss = total_loss / batch_count
        avg_cls = cls_loss_sum / batch_count if cls_loss_sum > 0 else 0
        avg_seg = seg_loss_sum / batch_count if seg_loss_sum > 0 else 0
        epoch_time = time.time() - start_time

        self.train_losses.append(avg_loss)
        self.cls_losses.append(avg_cls)
        self.seg_losses.append(avg_seg)
        self.epoch_times.append(epoch_time)

        if self.is_main_process:
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Loss: {avg_loss:.4f} (Cls: {avg_cls:.4f}, Seg: {avg_seg:.4f})")
            print(f"  Time: {epoch_time:.1f}s")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.2e}")

            self.writer.add_scalar('epoch/train_loss', avg_loss, epoch)
            self.writer.add_scalar('epoch/cls_loss', avg_cls, epoch)
            self.writer.add_scalar('epoch/seg_loss', avg_seg, epoch)
            self.writer.add_scalar('epoch/time', epoch_time, epoch)

        return avg_loss

    def save_checkpoint(self, name: str):
        """保存checkpoint"""
        if not self.is_main_process:
            return

        # 获取模型state_dict (处理DDP)
        model_state = self.model.module.state_dict() if self.is_distributed else self.model.state_dict()

        checkpoint = {
            'epoch': len(self.train_losses),  # 当前完成的epoch数
            'global_step': self.global_step,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'cls_losses': self.cls_losses,
            'seg_losses': self.seg_losses,
            'val_accuracies': self.val_accuracies,
            'val_f1_scores': self.val_f1_scores,
            'epoch_times': self.epoch_times,
            'best_epoch': self.best_epoch,
            'best_val_metric': self.best_val_metric,
        }

        path = self.checkpoint_dir / f'checkpoint_{name}.pth'
        torch.save(checkpoint, path)

    def _load_model_state_dict(self, state_dict: dict):
        """加载模型权重（自动处理DDP包装）"""
        if self.is_distributed:
            self.model.module.load_state_dict(state_dict)
        else:
            self.model.load_state_dict(state_dict)

    def load_checkpoint(self, checkpoint_path: str):
        """加载checkpoint恢复训练"""
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        if self.is_main_process:
            print(f"\nLoading checkpoint from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 加载模型状态
        self._load_model_state_dict(checkpoint['model_state_dict'])

        # 加载优化器和调度器状态
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 恢复训练状态
        self.global_step = checkpoint.get('global_step', 0)
        self.train_losses = checkpoint.get('train_losses', [])
        self.cls_losses = checkpoint.get('cls_losses', [])
        self.seg_losses = checkpoint.get('seg_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        self.val_f1_scores = checkpoint.get('val_f1_scores', [])
        self.epoch_times = checkpoint.get('epoch_times', [])
        self.best_epoch = checkpoint.get('best_epoch', 0)
        self.best_val_metric = checkpoint.get('best_val_metric', 0.0)

        start_epoch = checkpoint.get('epoch', 0)

        if self.is_main_process:
            print(f"✓ Checkpoint loaded successfully")
            print(f"  Completed epochs: {start_epoch}")
            print(f"  Resuming from epoch: {start_epoch + 1}")
            print(f"  Global step: {self.global_step}")
            if self.train_losses:
                best_loss = min(self.train_losses)
                print(f"  Best train loss: {best_loss:.4f} (at epoch {self.best_epoch})")
            if self.val_f1_scores:
                best_f1 = max(self.val_f1_scores)
                print(f"  Best val F1: {best_f1*100:.2f}% (at epoch {self.best_epoch})")
            if not self.train_losses and not self.val_f1_scores:
                print(f"  No training history found")

        return start_epoch

    def plot_curves(self):
        """绘制训练曲线"""
        if not self.is_main_process:
            return

        # 根据是否有验证数据决定子图布局
        has_validation = len(self.val_accuracies) > 0
        if has_validation:
            fig, axes = plt.subplots(2, 3, figsize=(20, 10))
        else:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        fig.suptitle('Training Curves', fontsize=16)

        epochs = range(1, len(self.train_losses) + 1)

        # Loss曲线
        ax_idx = (0, 0)
        axes[ax_idx].plot(epochs, self.train_losses, 'b-', label='Total Loss')
        axes[ax_idx].set_xlabel('Epoch')
        axes[ax_idx].set_ylabel('Loss')
        axes[ax_idx].set_title('Training Loss')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True)

        # 分类和分割Loss
        ax_idx = (0, 1)
        axes[ax_idx].plot(epochs, self.cls_losses, 'r-', label='Cls Loss')
        axes[ax_idx].plot(epochs, self.seg_losses, 'g-', label='Seg Loss')
        axes[ax_idx].set_xlabel('Epoch')
        axes[ax_idx].set_ylabel('Loss')
        axes[ax_idx].set_title('Classification vs Segmentation Loss')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True)

        if has_validation:
            # 验证准确率和F1
            ax_idx = (0, 2)
            val_epochs = range(1, len(self.val_accuracies) + 1)
            axes[ax_idx].plot(val_epochs, [acc*100 for acc in self.val_accuracies], 'b-', marker='o', label='Accuracy')
            axes[ax_idx].plot(val_epochs, [f1*100 for f1 in self.val_f1_scores], 'g-', marker='s', label='F1 Score')
            axes[ax_idx].set_xlabel('Epoch')
            axes[ax_idx].set_ylabel('Percentage (%)')
            axes[ax_idx].set_title('Validation Metrics')
            axes[ax_idx].legend()
            axes[ax_idx].grid(True)
            axes[ax_idx].set_ylim([0, 105])

        # 训练时间
        ax_idx = (1, 0)
        axes[ax_idx].plot(epochs, self.epoch_times, 'm-')
        axes[ax_idx].set_xlabel('Epoch')
        axes[ax_idx].set_ylabel('Time (s)')
        axes[ax_idx].set_title('Time per Epoch')
        axes[ax_idx].grid(True)

        # 学习率(从config估算)
        ax_idx = (1, 1)
        lrs = [self.config['learning_rate'] * (0.5 * (1 + np.cos(np.pi * e / self.config['epochs'])))
               for e in epochs]
        axes[ax_idx].plot(epochs, lrs, 'c-')
        axes[ax_idx].set_xlabel('Epoch')
        axes[ax_idx].set_ylabel('Learning Rate')
        axes[ax_idx].set_title('Learning Rate Schedule')
        axes[ax_idx].set_yscale('log')
        axes[ax_idx].grid(True)

        if has_validation:
            # 训练Loss vs 验证F1 (双y轴)
            ax_idx = (1, 2)
            ax1 = axes[ax_idx]
            ax2 = ax1.twinx()

            color1 = 'tab:blue'
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Training Loss', color=color1)
            line1 = ax1.plot(epochs, self.train_losses, color=color1, label='Train Loss')
            ax1.tick_params(axis='y', labelcolor=color1)
            ax1.grid(True, alpha=0.3)

            color2 = 'tab:green'
            ax2.set_ylabel('Validation F1 (%)', color=color2)
            val_epochs = range(1, len(self.val_f1_scores) + 1)
            line2 = ax2.plot(val_epochs, [f1*100 for f1 in self.val_f1_scores], color=color2, marker='o', label='Val F1')
            ax2.tick_params(axis='y', labelcolor=color2)

            # 合并图例
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper right')
            ax1.set_title('Training Loss vs Validation F1')

        plt.tight_layout()
        save_path = Path(self.config['output_dir']) / 'visualizations' / 'training_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\n✓ Training curves saved: {save_path}")

    def evaluate_checkpoints_post_training(self, top_k: int = 3):
        """
        训练结束后，对所有epoch checkpoints执行交叉验证，先按F1挑选top_k，再以mask精度选最佳
        """
        if not self.is_main_process:
            return None

        if self.validator is None:
            print("\nPost-Training Selection: validator disabled, skipping checkpoint ranking.")
            return None

        def _extract_epoch(path: Path) -> int:
            match = re.search(r'checkpoint_epoch_(\d+)', path.name)
            return int(match.group(1)) if match else -1

        checkpoint_paths = sorted(
            self.checkpoint_dir.glob('checkpoint_epoch_*.pth'),
            key=_extract_epoch
        )
        if not checkpoint_paths:
            print("\nPost-Training Selection: no per-epoch checkpoints found.")
            return None

        print(f"\n{'='*60}")
        print(f"  Post-Training Checkpoint Selection (top {top_k} by F1, mask dice tie-break)")
        print(f"{'='*60}")

        selection_records = []
        final_checkpoint_path = self.checkpoint_dir / 'checkpoint_final.pth'

        for ckpt_path in checkpoint_paths:
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            epoch_idx = checkpoint.get('epoch', None)
            self._load_model_state_dict(checkpoint['model_state_dict'])
            print(f"  Evaluating {ckpt_path.name} (epoch {epoch_idx}) ...")
            val_results = self.validator.validate_all_folds()
            record = {
                'path': str(ckpt_path),
                'name': ckpt_path.name,
                'epoch': int(epoch_idx) if epoch_idx is not None else None,
                'f1': float(val_results['f1_score']),
                'accuracy': float(val_results['accuracy']),
                'mask_iou': float(val_results['mask_iou']),
                'mask_dice': float(val_results['mask_dice']),
                'total_samples': int(val_results['total_samples']),
                'ng_mask_samples': int(val_results['ng_samples_with_mask'])
            }
            selection_records.append(record)

        if not selection_records:
            print("  No checkpoints evaluated.")
            return None

        selection_records.sort(key=lambda x: x['f1'], reverse=True)
        top_k_records = selection_records[:top_k]
        best_record = max(top_k_records, key=lambda x: (x['mask_dice'], x['mask_iou']))

        print("\n  Top models by F1:")
        for idx, rec in enumerate(top_k_records, 1):
            print(f"    {idx}. {rec['name']} → F1 {rec['f1']*100:.2f}% | Mask Dice {rec['mask_dice']*100:.2f}%")

        print(f"\n  Selected best checkpoint: {best_record['name']} (mask dice {best_record['mask_dice']*100:.2f}%)")

        best_ckpt_path = Path(best_record['path'])
        best_copy_path = self.checkpoint_dir / 'checkpoint_best.pth'
        shutil.copy2(best_ckpt_path, best_copy_path)
        print(f"  ✓ Copied to {best_copy_path}")

        summary = {
            'evaluated': selection_records,
            'top_k': top_k_records,
            'best': best_record
        }

        summary_path = Path(self.config['output_dir']) / 'post_training_selection.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"  ✓ Selection summary saved: {summary_path}")

        # 恢复最终checkpoint的权重，保持状态一致
        if final_checkpoint_path.exists():
            final_checkpoint = torch.load(final_checkpoint_path, map_location=self.device)
            self._load_model_state_dict(final_checkpoint['model_state_dict'])

        self.best_epoch = best_record.get('epoch', self.best_epoch)
        self.best_val_metric = best_record['f1']
        self.selection_results = summary
        return summary

    def train(self, start_epoch: int = 0):
        """完整训练流程"""
        if self.is_main_process:
            print(f"\n{'='*60}")
            print(f"  Training Started")
            print(f"{'='*60}")
            if start_epoch > 0:
                print(f"  Resuming from epoch: {start_epoch + 1}")
            print(f"  Target epochs: {self.config['epochs']}")
            print(f"  Batch Size: {self.config['batch_size']} × {self.world_size} GPUs")
            print(f"  Checkpoints: Every epoch → {self.checkpoint_dir}")
            print(f"{'='*60}\n")

        start_time = time.time()

        for epoch in range(start_epoch + 1, self.config['epochs'] + 1):
            # 训练
            if self.is_distributed:
                self.train_loader.sampler.set_epoch(epoch)

            avg_loss = self.train_epoch(epoch)

            # 学习率调整
            self.scheduler.step()

            # 每个epoch都保存checkpoint，供事后模型选择使用
            if self.is_main_process:
                self.save_checkpoint(f'epoch_{epoch}')

        # 训练完成
        total_time = time.time() - start_time

        if self.is_main_process:
            # 保存最终模型
            self.save_checkpoint('final')

            selection_summary = self.evaluate_checkpoints_post_training(top_k=3)

            # 绘制曲线
            self.plot_curves()

            print(f"\n{'='*60}")
            print(f"  Training Completed!")
            print(f"{'='*60}")
            print(f"  Total Time: {total_time/60:.1f} min")
            print(f"  Completed Epochs: {self.config['epochs']}")

            # 显示最佳指标
            if selection_summary is not None:
                best = selection_summary['best']
                print(f"  Post-Train Best (F1→Mask): {best['name']}")
                print(f"    F1: {best['f1']*100:.2f}% | Mask Dice: {best['mask_dice']*100:.2f}%")
            else:
                best_train_loss = min(self.train_losses) if self.train_losses else float('inf')
                if self.train_losses:
                    best_train_epoch = int(np.argmin(self.train_losses)) + 1
                else:
                    best_train_epoch = 0
                print(f"  Best Train Loss: {best_train_loss:.4f} (at epoch {best_train_epoch})")

            print(f"  Checkpoints: {self.checkpoint_dir}")
            print(f"  TensorBoard: tensorboard --logdir {Path(self.config['output_dir'])/  'logs'}")
            print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='4-GPU Few-shot Training')

    # 模型
    parser.add_argument('--model_type', type=str, default='fewshot')
    parser.add_argument('--backbone', type=str, default='resnet50')

    # 数据
    parser.add_argument('--data_root', type=str, default='/home/xsuper/sxr/ml/data')
    parser.add_argument('--meta_path', type=str, default='/home/xsuper/sxr/ml/data/meta.json')

    # 训练
    parser.add_argument('--batch_size', type=int, default=16, help='Per GPU batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, nargs=2, default=[384, 384])

    # 输出
    parser.add_argument('--output_dir', type=str, default='./outputs/fewshot')

    # 验证
    parser.add_argument('--use_validation', action='store_true', default=True, help='Enable validation during training')
    parser.add_argument('--no_validation', dest='use_validation', action='store_false', help='Disable validation')
    parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for cross-validation (default: 5)')

    # 恢复训练
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint path')

    # 分布式
    parser.add_argument("--local_rank", "--local-rank", type=int, default=None)

    args = parser.parse_args()

    # 分布式设置
    rank, world_size, local_rank = setup_distributed()
    if local_rank != -1:
        args.local_rank = local_rank

    # 所有类别
    all_classes = [
        'audio_jack_socket', 'battery', 'button_battery_holder',
        'chip-inductor', 'connector', 'flower_copper_shape',
        'gear', 'hex_plug', 'lock', 'mouse_socket',
        'pencil_sharpener', 'thyristor'
    ]

    # 配置
    config = {
        'model_type': args.model_type,
        'backbone': args.backbone,
        'pretrained': True,
        'feature_dim': 2048,
        'data_root': args.data_root,
        'meta_path': args.meta_path,
        'class_names': all_classes,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'num_workers': args.num_workers,
        'image_size': args.image_size,
        'output_dir': args.output_dir,
        'use_amp': True,
        'use_validation': args.use_validation,
        'k_folds': args.k_folds
    }

    # 保存配置
    if args.local_rank <= 0:
        Path(config['output_dir']).mkdir(parents=True, exist_ok=True)
        with open(Path(config['output_dir']) / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

    # 训练
    trainer = Trainer(config, local_rank=args.local_rank)

    # 如果指定了resume，加载checkpoint
    start_epoch = 0
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)

    trainer.train(start_epoch=start_epoch)

    # 清理
    if args.local_rank != -1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
