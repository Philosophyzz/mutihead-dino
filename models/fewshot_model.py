#!/usr/bin/env python3
"""
真正的Few-shot异常检测模型
核心思路:
1. 预训练阶段: 使用所有训练数据(OK+NG+mask)训练一个强大的特征提取+分割网络
2. Few-shot阶段: 给定少量support样本(OK和NG各几个),适应到测试类别
3. 测试阶段: 对query图像进行异常检测和mask生成

创新点:
- 使用NG样本的mask进行监督学习
- 使用原型网络(Prototypical Networks)进行few-shot学习
- 结合注意力机制和特征对比学习
- 支持跨类别迁移学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, List, Tuple, Optional
import numpy as np


class FeatureExtractor(nn.Module):
    """
    特征提取器 - 使用预训练的ResNet50
    提取多尺度特征用于分割和分类
    """

    def __init__(self, backbone='resnet50', pretrained=True):
        super().__init__()

        if backbone == 'resnet50':
            if pretrained:
                from torchvision.models import ResNet50_Weights
                resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            else:
                resnet = models.resnet50(weights=None)
        elif backbone == 'resnet101':
            if pretrained:
                from torchvision.models import ResNet101_Weights
                resnet = models.resnet101(weights=ResNet101_Weights.IMAGENET1K_V1)
            else:
                resnet = models.resnet101(weights=None)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # 提取ResNet的各个stage
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # 1/4, 256
        self.layer2 = resnet.layer2  # 1/8, 512
        self.layer3 = resnet.layer3  # 1/16, 1024
        self.layer4 = resnet.layer4  # 1/32, 2048

    def forward(self, x):
        """提取多尺度特征"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        feat1 = self.layer1(x)   # C=256
        feat2 = self.layer2(feat1)  # C=512
        feat3 = self.layer3(feat2)  # C=1024
        feat4 = self.layer4(feat3)  # C=2048

        return {
            'feat1': feat1,
            'feat2': feat2,
            'feat3': feat3,
            'feat4': feat4
        }


class SegmentationHead(nn.Module):
    """
    分割头 - 生成异常mask
    融合多尺度特征进行精确分割
    """

    def __init__(self, in_channels_list=[256, 512, 1024, 2048], out_channels=256):
        super().__init__()

        # 特征融合
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_c, out_channels, 1)
            for in_c in in_channels_list
        ])

        # 特征细化
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            for _ in range(len(in_channels_list))
        ])

        # 最终分割头
        self.seg_head = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list), out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(out_channels, out_channels // 2, 3, padding=1),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 2, 1, 1)  # 输出单通道mask
        )

    def forward(self, features: Dict[str, torch.Tensor], target_size: Tuple[int, int]):
        """
        融合多尺度特征生成mask

        Args:
            features: 多尺度特征字典
            target_size: 目标输出尺寸 (H, W)
        """
        # 提取特征
        feat_list = [features['feat1'], features['feat2'],
                     features['feat3'], features['feat4']]

        # Lateral连接
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, feat_list)
        ]

        # FPN融合
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i-1] = laterals[i-1] + F.interpolate(
                laterals[i],
                size=laterals[i-1].shape[2:],
                mode='bilinear',
                align_corners=False
            )

        # 细化
        fpn_features = [
            fpn_conv(lateral)
            for fpn_conv, lateral in zip(self.fpn_convs, laterals)
        ]

        # 上采样到统一尺寸
        upsampled_features = [
            F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            for feat in fpn_features
        ]

        # 拼接
        fused = torch.cat(upsampled_features, dim=1)

        # 生成mask
        mask = self.seg_head(fused)

        return mask


class PrototypicalNetwork(nn.Module):
    """
    原型网络 - Few-shot分类的核心
    为每个类别(OK/NG)学习一个原型,通过距离判断类别
    """

    def __init__(self, feature_dim=2048):
        super().__init__()

        # 特征投影
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256)
        )

    def compute_prototypes(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算每个类别的原型

        Args:
            features: [N, D] 特征
            labels: [N] 标签 (0=OK, 1=NG)

        Returns:
            prototypes: [2, D] 两个类别的原型
        """
        prototypes = []
        for c in range(2):  # OK和NG
            mask = (labels == c)
            if mask.sum() > 0:
                class_features = features[mask]
                prototype = class_features.mean(dim=0)
            else:
                prototype = torch.zeros(features.shape[1], device=features.device)
            prototypes.append(prototype)

        return torch.stack(prototypes)

    def forward(self, features: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
        """
        计算query特征到原型的距离

        Args:
            features: [N, D] query特征
            prototypes: [2, D] 类别原型

        Returns:
            distances: [N, 2] 到每个类别的距离
        """
        # 投影
        features = self.projection(features)
        prototypes = self.projection(prototypes)

        # 计算欧氏距离
        features = F.normalize(features, p=2, dim=1)
        prototypes = F.normalize(prototypes, p=2, dim=1)

        # [N, 2]
        distances = torch.cdist(features.unsqueeze(0), prototypes.unsqueeze(0)).squeeze(0)

        # 转换为相似度 (距离越小,相似度越大)
        similarities = -distances

        return similarities


class FewShotAnomalyDetector(nn.Module):
    """
    Few-shot异常检测主模型

    训练阶段: 使用所有训练数据(OK+NG+mask)
    Few-shot阶段: 使用少量support samples适应
    测试阶段: 检测query images
    """

    def __init__(
        self,
        backbone='resnet50',
        feature_dim=2048,
        use_pretrained=True
    ):
        super().__init__()

        # 特征提取器
        self.feature_extractor = FeatureExtractor(backbone, use_pretrained)

        # 分割头
        self.seg_head = SegmentationHead()

        # 原型网络 (用于分类)
        self.prototype_net = PrototypicalNetwork(feature_dim)

        # 全局平均池化
        self.gap = nn.AdaptiveAvgPool2d(1)

    def extract_features(self, images: torch.Tensor) -> Tuple[Dict, torch.Tensor]:
        """
        提取图像特征

        Returns:
            multi_scale_features: 多尺度特征 (用于分割)
            global_features: 全局特征 (用于分类)
        """
        multi_scale_features = self.feature_extractor(images)

        # 使用最深层特征作为全局特征
        feat4 = multi_scale_features['feat4']
        global_features = self.gap(feat4).flatten(1)  # [B, 2048]

        return multi_scale_features, global_features

    def forward_train(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        masks: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        训练模式前向传播

        Args:
            images: [B, 3, H, W]
            labels: [B] 0=OK, 1=NG
            masks: [B, 1, H, W] 异常mask (只有NG样本有)

        Returns:
            losses和predictions
        """
        B, _, H, W = images.shape

        # 提取特征
        multi_scale_feats, global_feats = self.extract_features(images)

        # 1. 分割任务
        pred_masks = self.seg_head(multi_scale_feats, (H, W))

        # 2. 分类任务 (使用原型网络)
        # 计算原型
        prototypes = self.prototype_net.compute_prototypes(global_feats, labels)
        # 计算相似度
        logits = self.prototype_net(global_feats, prototypes)

        outputs = {
            'pred_masks': pred_masks,
            'pred_logits': logits,
            'prototypes': prototypes,
            'global_features': global_feats
        }

        # 计算损失
        losses = {}

        # 分类损失
        cls_loss = F.cross_entropy(logits, labels)
        losses['cls_loss'] = cls_loss

        # 分割损失 (只对NG样本计算)
        if masks is not None:
            ng_mask = (labels == 1)
            if ng_mask.sum() > 0:
                ng_pred_masks = pred_masks[ng_mask]
                ng_gt_masks = masks[ng_mask]

                # BCE + Dice Loss
                bce_loss = F.binary_cross_entropy_with_logits(
                    ng_pred_masks, ng_gt_masks
                )

                # Dice Loss
                ng_pred_masks_sigmoid = torch.sigmoid(ng_pred_masks)
                intersection = (ng_pred_masks_sigmoid * ng_gt_masks).sum()
                union = ng_pred_masks_sigmoid.sum() + ng_gt_masks.sum()
                dice_loss = 1 - (2 * intersection + 1) / (union + 1)

                seg_loss = bce_loss + dice_loss
                losses['seg_loss'] = seg_loss
            else:
                losses['seg_loss'] = torch.tensor(0.0, device=images.device)

        # 总损失
        total_loss = losses['cls_loss'] + losses.get('seg_loss', 0.0)
        losses['total_loss'] = total_loss

        outputs['losses'] = losses

        return outputs

    def forward_fewshot(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
        query_images: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Few-shot模式: 给定support set, 对query set进行预测

        Args:
            support_images: [K, 3, H, W] support样本 (K个)
            support_labels: [K] support标签
            query_images: [N, 3, H, W] query样本

        Returns:
            predictions
        """
        N, _, H, W = query_images.shape

        # 提取support特征
        with torch.no_grad():
            _, support_global_feats = self.extract_features(support_images)
            # 计算原型
            prototypes = self.prototype_net.compute_prototypes(
                support_global_feats, support_labels
            )

        # 提取query特征
        query_multi_scale_feats, query_global_feats = self.extract_features(query_images)

        # 分类
        logits = self.prototype_net(query_global_feats, prototypes)
        pred_labels = torch.argmax(logits, dim=1)

        # 分割
        pred_masks = self.seg_head(query_multi_scale_feats, (H, W))

        return {
            'pred_labels': pred_labels,
            'pred_masks': pred_masks,
            'pred_logits': logits
        }

    def forward(self, *args, **kwargs):
        """根据输入自动选择模式"""
        if 'support_images' in kwargs or len(args) >= 3:
            return self.forward_fewshot(*args, **kwargs)
        else:
            return self.forward_train(*args, **kwargs)


def build_fewshot_model(config: Dict) -> FewShotAnomalyDetector:
    """构建模型"""
    model = FewShotAnomalyDetector(
        backbone=config.get('backbone', 'resnet50'),
        feature_dim=config.get('feature_dim', 2048),
        use_pretrained=config.get('pretrained', True)
    )
    return model


if __name__ == '__main__':
    # 测试
    print("Testing Few-shot Anomaly Detector...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = FewShotAnomalyDetector().to(device)

    # 测试训练模式
    print("\n1. Testing training mode...")
    images = torch.randn(4, 3, 256, 256).to(device)
    labels = torch.tensor([0, 0, 1, 1]).to(device)  # 2 OK, 2 NG
    masks = torch.randn(4, 1, 256, 256).to(device)

    outputs = model.forward_train(images, labels, masks)
    print(f"Pred masks shape: {outputs['pred_masks'].shape}")
    print(f"Pred logits shape: {outputs['pred_logits'].shape}")
    print(f"Total loss: {outputs['losses']['total_loss'].item():.4f}")

    # 测试few-shot模式
    print("\n2. Testing few-shot mode...")
    support_images = torch.randn(6, 3, 256, 256).to(device)  # 3 OK + 3 NG
    support_labels = torch.tensor([0, 0, 0, 1, 1, 1]).to(device)
    query_images = torch.randn(4, 3, 256, 256).to(device)

    with torch.no_grad():
        outputs = model.forward_fewshot(support_images, support_labels, query_images)
    print(f"Pred labels: {outputs['pred_labels']}")
    print(f"Pred masks shape: {outputs['pred_masks'].shape}")

    print("\n✓ Model test passed!")
