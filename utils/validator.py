#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练过程中的验证模块
扫描data目录下的训练数据，使用K折交叉验证进行验证
"""

import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image
from sklearn.model_selection import KFold
from collections import defaultdict
import glob


class CrossValidationValidator:
    """K折交叉验证器 - 基于data目录扫描"""

    def __init__(self, model, config: Dict, device: torch.device, is_distributed: bool = False, k_folds: int = 5):
        """
        Args:
            model: 训练的模型
            config: 配置字典
            device: 设备
            is_distributed: 是否分布式训练
            k_folds: K折交叉验证的折数
        """
        self.model = model
        self.config = config
        self.device = device
        self.is_distributed = is_distributed
        self.k_folds = k_folds

        self.data_root = Path(config['data_root'])
        self.class_names = config['class_names']

        # 扫描训练数据
        print(f"  Scanning training data from {self.data_root}...")
        self.train_samples = self._scan_training_data()
        print(f"  Found {len(self.train_samples)} training samples")

        # 创建交叉验证折
        self.create_cv_folds()

        # 当前使用的验证折索引
        self.current_fold = 0

    def _scan_training_data(self) -> List[Dict]:
        """扫描data目录下的所有训练数据"""
        samples = []

        for cls_name in self.class_names:
            cls_dir = self.data_root / cls_name

            if not cls_dir.exists():
                print(f"  Warning: Class directory not found: {cls_dir}")
                continue

            # 扫描OK样本
            ok_dir = cls_dir / 'OK'
            if ok_dir.exists():
                for img_path in ok_dir.rglob('*.png'):
                    samples.append({
                        'img_path': str(img_path.relative_to(self.data_root)),
                        'abs_path': str(img_path),
                        'class_name': cls_name,
                        'specie_name': 'OK',
                        'label': 0  # 0表示正常
                    })

            # 扫描NG样本
            ng_dir = cls_dir / 'NG'
            if ng_dir.exists():
                for img_path in ng_dir.rglob('*.png'):
                    # 获取缺陷类型（上一级目录名）
                    specie_name = img_path.parent.name
                    samples.append({
                        'img_path': str(img_path.relative_to(self.data_root)),
                        'abs_path': str(img_path),
                        'class_name': cls_name,
                        'specie_name': specie_name,
                        'label': 1  # 1表示异常
                    })

        return samples

    def create_cv_folds(self):
        """创建K折交叉验证的数据分割"""
        # 按类别分层采样
        class_samples = defaultdict(list)
        for idx, sample in enumerate(self.train_samples):
            class_samples[sample['class_name']].append(idx)

        # 为每个类别创建K折
        self.fold_indices = [[] for _ in range(self.k_folds)]

        for cls_name, indices in class_samples.items():
            np.random.shuffle(indices)
            kf = KFold(n_splits=self.k_folds, shuffle=True, random_state=42)

            for fold_idx, (_, val_idx) in enumerate(kf.split(indices)):
                fold_val_indices = [indices[i] for i in val_idx]
                self.fold_indices[fold_idx].extend(fold_val_indices)

        # 打乱每折的索引
        for fold_idx in range(self.k_folds):
            np.random.shuffle(self.fold_indices[fold_idx])

    def set_fold(self, fold_idx: int):
        """设置当前使用的验证折"""
        if fold_idx < 0 or fold_idx >= self.k_folds:
            raise ValueError(f"Invalid fold index: {fold_idx}. Must be in [0, {self.k_folds-1}]")
        self.current_fold = fold_idx

    def get_val_indices(self, fold_idx: int = None) -> List[int]:
        """获取指定折的验证集索引"""
        if fold_idx is None:
            fold_idx = self.current_fold
        return self.fold_indices[fold_idx]

    def get_train_indices(self, fold_idx: int = None) -> List[int]:
        """获取指定折的训练集索引（其他所有折）"""
        if fold_idx is None:
            fold_idx = self.current_fold

        train_indices = []
        for i in range(self.k_folds):
            if i != fold_idx:
                train_indices.extend(self.fold_indices[i])
        return train_indices

    @torch.no_grad()
    def validate(self, fold_idx: int = None) -> Dict:
        """
        在指定折的验证集上进行验证

        Args:
            fold_idx: 验证折索引，None表示使用current_fold

        Returns:
            验证结果字典
        """
        if fold_idx is None:
            fold_idx = self.current_fold

        model = self.model.module if self.is_distributed else self.model
        model.eval()

        # 创建transforms
        from torchvision import transforms as T
        transform = T.Compose([
            T.Resize(tuple(self.config['image_size'])),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # 获取验证集和训练集索引
        val_indices = self.get_val_indices(fold_idx)
        train_indices = self.get_train_indices(fold_idx)

        # 准备support set（从训练集中的OK样本）
        ok_support_features = self._prepare_support_features(train_indices, transform, n_samples=5)

        # 统计变量 - 分类
        total_samples = 0
        correct_predictions = 0
        tp, tn, fp, fn = 0, 0, 0, 0

        # 统计变量 - mask (仅对NG样本)
        ng_samples_with_mask = 0
        total_mask_iou = 0.0
        total_mask_dice = 0.0

        # 在验证集上评估
        for idx in val_indices:
            sample = self.train_samples[idx]

            # 加载图像
            img_path = Path(sample['abs_path'])
            if not img_path.exists():
                continue

            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(self.device)

            # 真实标签
            true_anomaly = sample['label']

            # 提取特征并预测mask
            multi_scale_features, global_features = model.extract_features(img_tensor)

            # 获取预测mask (如果有分割头)
            pred_mask = None
            if hasattr(model, 'seg_head'):
                pred_mask = model.seg_head(multi_scale_features, img_tensor.shape[2:])  # [1, 1, H, W]

            # 计算与OK原型的距离
            distances = torch.cdist(global_features, ok_support_features.mean(dim=0, keepdim=True))
            distance = distances[0, 0].item()

            # 预测: 距离大于阈值则为异常
            threshold = self._get_adaptive_threshold(ok_support_features)
            predicted_anomaly = 1 if distance > threshold else 0

            # 统计分类准确率
            total_samples += 1
            if predicted_anomaly == true_anomaly:
                correct_predictions += 1
                if true_anomaly == 1:
                    tp += 1
                else:
                    tn += 1
            else:
                if predicted_anomaly == 1:
                    fp += 1
                else:
                    fn += 1

            # 评估mask (仅对NG样本且有GT mask的)
            if true_anomaly == 1 and pred_mask is not None:
                # 查找对应的mask文件
                mask_path = self._find_mask_path(img_path)
                if mask_path and mask_path.exists():
                    # 加载GT mask
                    gt_mask = Image.open(mask_path).convert('L')
                    gt_mask = np.array(gt_mask)
                    gt_mask = (gt_mask > 127).astype(np.float32)  # 二值化

                    # Resize GT mask到预测mask的尺寸
                    import cv2
                    pred_h, pred_w = pred_mask.shape[2:]
                    gt_mask = cv2.resize(gt_mask, (pred_w, pred_h), interpolation=cv2.INTER_NEAREST)
                    gt_mask_tensor = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0).to(self.device)

                    # 预测mask二值化
                    pred_mask_binary = (torch.sigmoid(pred_mask) > 0.5).float()

                    # 计算IoU和Dice
                    iou = self._compute_iou(pred_mask_binary, gt_mask_tensor)
                    dice = self._compute_dice(pred_mask_binary, gt_mask_tensor)

                    total_mask_iou += iou
                    total_mask_dice += dice
                    ng_samples_with_mask += 1

        # 计算分类指标
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # 计算mask指标
        avg_mask_iou = total_mask_iou / ng_samples_with_mask if ng_samples_with_mask > 0 else 0.0
        avg_mask_dice = total_mask_dice / ng_samples_with_mask if ng_samples_with_mask > 0 else 0.0

        results = {
            'fold': fold_idx,
            # 分类指标
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'total_samples': total_samples,
            'correct': correct_predictions,
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn,
            # Mask指标
            'mask_iou': avg_mask_iou,
            'mask_dice': avg_mask_dice,
            'ng_samples_with_mask': ng_samples_with_mask
        }

        return results

    @torch.no_grad()
    def validate_all_folds(self) -> Dict:
        """
        在所有折上进行验证，返回平均结果

        Returns:
            平均验证结果
        """
        all_results = []

        for fold_idx in range(self.k_folds):
            fold_results = self.validate(fold_idx)
            all_results.append(fold_results)

        # 计算平均指标
        avg_results = {
            # 分类指标
            'accuracy': np.mean([r['accuracy'] for r in all_results]),
            'precision': np.mean([r['precision'] for r in all_results]),
            'recall': np.mean([r['recall'] for r in all_results]),
            'f1_score': np.mean([r['f1_score'] for r in all_results]),
            'total_samples': sum([r['total_samples'] for r in all_results]),
            'correct': sum([r['correct'] for r in all_results]),
            'tp': sum([r['tp'] for r in all_results]),
            'tn': sum([r['tn'] for r in all_results]),
            'fp': sum([r['fp'] for r in all_results]),
            'fn': sum([r['fn'] for r in all_results]),
            # Mask指标
            'mask_iou': np.mean([r['mask_iou'] for r in all_results]),
            'mask_dice': np.mean([r['mask_dice'] for r in all_results]),
            'ng_samples_with_mask': sum([r['ng_samples_with_mask'] for r in all_results]),
            'fold_results': all_results  # 保留每折的详细结果
        }

        return avg_results

    def _prepare_support_features(self, train_indices: List[int], transform, n_samples: int = 5) -> torch.Tensor:
        """
        从训练集中准备support set的特征

        Args:
            train_indices: 训练集索引
            transform: 图像变换
            n_samples: support样本数量

        Returns:
            OK样本的特征张量
        """
        model = self.model.module if self.is_distributed else self.model
        model.eval()

        # 收集OK样本
        ok_indices = [idx for idx in train_indices if self.train_samples[idx]['label'] == 0]

        # 随机选择n_samples个
        n_selected = min(n_samples, len(ok_indices))
        selected_indices = np.random.choice(ok_indices, n_selected, replace=False)

        # 加载并提取特征
        support_features = []
        for idx in selected_indices:
            sample = self.train_samples[idx]
            img_path = Path(sample['abs_path'])

            if not img_path.exists():
                continue

            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                _, global_features = model.extract_features(img_tensor)
                support_features.append(global_features)

        if not support_features:
            raise RuntimeError("No valid support samples found!")

        support_features = torch.cat(support_features, dim=0)
        return support_features

    def _get_adaptive_threshold(self, support_features: torch.Tensor) -> float:
        """
        基于support set计算自适应阈值

        Args:
            support_features: support样本的特征

        Returns:
            阈值
        """
        # 计算support样本之间的平均距离
        prototype = support_features.mean(dim=0, keepdim=True)
        distances = torch.cdist(support_features, prototype)
        mean_dist = distances.mean().item()
        std_dist = distances.std().item()

        # 阈值 = 均值 + 2*标准差 (覆盖约95%的正常样本)
        threshold = mean_dist + 2 * std_dist

        return threshold

    def _find_mask_path(self, img_path: Path) -> Path:
        """
        根据图像路径查找对应的mask路径

        Args:
            img_path: 图像文件路径

        Returns:
            Mask文件路径，如果不存在返回None
        """
        # mask文件命名规则: 原文件名_mask.png
        mask_path = img_path.parent / f"{img_path.stem}_mask.png"
        return mask_path if mask_path.exists() else None

    def _compute_iou(self, pred: torch.Tensor, gt: torch.Tensor) -> float:
        """
        计算IoU (Intersection over Union)

        Args:
            pred: 预测mask [1, 1, H, W]
            gt: 真实mask [1, 1, H, W]

        Returns:
            IoU分数
        """
        intersection = (pred * gt).sum().item()
        union = (pred + gt - pred * gt).sum().item()
        iou = intersection / (union + 1e-8)
        return iou

    def _compute_dice(self, pred: torch.Tensor, gt: torch.Tensor) -> float:
        """
        计算Dice系数

        Args:
            pred: 预测mask [1, 1, H, W]
            gt: 真实mask [1, 1, H, W]

        Returns:
            Dice分数
        """
        intersection = (pred * gt).sum().item()
        dice = (2.0 * intersection) / (pred.sum().item() + gt.sum().item() + 1e-8)
        return dice

    def save_fold_info(self, output_path: str):
        """保存交叉验证折的信息"""
        fold_info = {
            'k_folds': self.k_folds,
            'total_samples': len(self.train_samples),
            'folds': []
        }

        for fold_idx in range(self.k_folds):
            val_indices = self.get_val_indices(fold_idx)
            train_indices = self.get_train_indices(fold_idx)

            fold_info['folds'].append({
                'fold_idx': fold_idx,
                'train_samples': len(train_indices),
                'val_samples': len(val_indices),
                'val_sample_paths': [self.train_samples[i]['img_path'] for i in val_indices[:10]]  # 前10个样本路径
            })

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(fold_info, f, indent=2, ensure_ascii=False)


def validate_model(model, config: Dict, device: torch.device,
                  is_distributed: bool = False, k_folds: int = 5) -> Dict:
    """
    便捷函数：使用交叉验证验证模型

    Args:
        model: 模型
        config: 配置
        device: 设备
        is_distributed: 是否分布式
        k_folds: K折数

    Returns:
        验证结果字典
    """
    validator = CrossValidationValidator(model, config, device, is_distributed, k_folds)
    results = validator.validate_all_folds()
    return results
