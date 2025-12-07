#!/usr/bin/env python3
"""
Zero-shot异常检测模型
使用CLIP进行zero-shot分类,结合SAM或自训练的分割头进行mask生成

核心思路:
1. 使用CLIP的视觉-语言对齐能力进行zero-shot分类
2. 预训练一个通用的异常分割网络
3. 结合两者进行zero-shot异常检测和定位
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional

try:
    from transformers import CLIPModel, CLIPProcessor
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("Warning: transformers not installed for CLIP")


class CLIPFeatureExtractor(nn.Module):
    """
    使用CLIP提取视觉特征
    """

    def __init__(self, clip_model='openai/clip-vit-large-patch14'):
        super().__init__()

        if not CLIP_AVAILABLE:
            raise ImportError("Please install transformers: pip install transformers")

        self.clip_model = CLIPModel.from_pretrained(clip_model)
        self.processor = CLIPProcessor.from_pretrained(clip_model)

        # 冻结CLIP
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.feature_dim = self.clip_model.config.vision_config.hidden_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        提取CLIP视觉特征

        Args:
            images: [B, 3, H, W] 已归一化的图像

        Returns:
            features: [B, D] 全局特征
        """
        # CLIP forward
        vision_outputs = self.clip_model.vision_model(pixel_values=images)

        # 使用[CLS] token的特征
        features = vision_outputs.pooler_output  # [B, D]

        return features

    def compute_text_features(self, texts: List[str]) -> torch.Tensor:
        """计算文本特征"""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(next(self.clip_model.parameters()).device) for k, v in inputs.items()}

        text_outputs = self.clip_model.get_text_features(**inputs)
        return text_outputs


class UniversalSegmentationHead(nn.Module):
    """
    通用分割头 - 在训练数据上预训练
    可以泛化到未见过的类别
    """

    def __init__(self, feature_dim=1024, hidden_dim=512):
        super().__init__()

        # 特征投影
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # 分割解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 1, 3, padding=1)
        )

    def forward(self, features: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        生成分割mask

        Args:
            features: [B, D] 全局特征
            target_size: (H, W) 目标尺寸

        Returns:
            masks: [B, 1, H, W]
        """
        B = features.shape[0]

        # 投影特征
        feats = self.feature_proj(features)  # [B, hidden_dim]

        # Reshape为空间特征图
        # 假设初始为16x16
        feats = feats.view(B, -1, 16, 16)

        # 解码
        masks = self.decoder(feats)

        # 调整到目标尺寸
        masks = F.interpolate(masks, size=target_size, mode='bilinear', align_corners=False)

        return masks


class ZeroShotAnomalyDetector(nn.Module):
    """
    Zero-shot异常检测器

    工作流程:
    1. 使用CLIP进行zero-shot分类 (OK vs NG)
    2. 如果分类为NG, 使用预训练的分割头生成mask
    """

    def __init__(
        self,
        clip_model='openai/clip-vit-large-patch14',
        use_universal_seg=True
    ):
        super().__init__()

        # CLIP特征提取器
        self.clip_extractor = CLIPFeatureExtractor(clip_model)

        # 通用分割头
        if use_universal_seg:
            self.seg_head = UniversalSegmentationHead(
                feature_dim=self.clip_extractor.feature_dim
            )
        else:
            self.seg_head = None

        # Zero-shot的文本提示模板
        self.text_templates = {
            'ok': [
                "a photo of a normal {}",
                "a photo of a good {}",
                "a photo of a defect-free {}"
            ],
            'ng': [
                "a photo of a defective {}",
                "a photo of a broken {}",
                "a photo of an abnormal {}"
            ]
        }

    def create_text_prompts(self, class_names: List[str]) -> Dict[str, torch.Tensor]:
        """
        为给定类别创建文本提示

        Args:
            class_names: 类别名称列表

        Returns:
            text_features: {'ok': [N, D], 'ng': [N, D]}
        """
        text_features = {}

        for key, templates in self.text_templates.items():
            texts = []
            for class_name in class_names:
                # 替换下划线为空格
                class_name_readable = class_name.replace('_', ' ').replace('-', ' ')
                for template in templates:
                    texts.append(template.format(class_name_readable))

            # 计算文本特征
            feats = self.clip_extractor.compute_text_features(texts)
            # 平均多个template
            feats = feats.view(len(class_names), len(templates), -1).mean(dim=1)
            text_features[key] = feats

        return text_features

    def forward_train(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        训练模式: 训练分割头 (CLIP部分冻结)

        Args:
            images: [B, 3, H, W]
            labels: [B] 0=OK, 1=NG
            masks: [B, 1, H, W]
            class_names: 类别名称列表
        """
        B, _, H, W = images.shape

        # 提取CLIP特征
        with torch.no_grad():
            clip_features = self.clip_extractor(images)

        outputs = {}

        # 如果有分割头,生成mask并计算损失
        if self.seg_head is not None and masks is not None:
            pred_masks = self.seg_head(clip_features, (H, W))
            outputs['pred_masks'] = pred_masks

            # 只对NG样本计算分割损失
            ng_mask = (labels == 1)
            if ng_mask.sum() > 0:
                ng_pred = pred_masks[ng_mask]
                ng_gt = masks[ng_mask]

                # BCE + Dice
                bce_loss = F.binary_cross_entropy_with_logits(ng_pred, ng_gt)

                pred_sigmoid = torch.sigmoid(ng_pred)
                intersection = (pred_sigmoid * ng_gt).sum()
                union = pred_sigmoid.sum() + ng_gt.sum()
                dice_loss = 1 - (2 * intersection + 1) / (union + 1)

                seg_loss = bce_loss + dice_loss
            else:
                seg_loss = torch.tensor(0.0, device=images.device)

            outputs['losses'] = {'seg_loss': seg_loss}

        return outputs

    def forward_zeroshot(
        self,
        images: torch.Tensor,
        class_names: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        Zero-shot推理

        Args:
            images: [B, 3, H, W]
            class_names: [B] 每个图像的类别名称

        Returns:
            predictions
        """
        B, _, H, W = images.shape

        # 提取图像特征
        image_features = self.clip_extractor(images)

        # 创建文本提示 (对所有唯一类别)
        unique_classes = list(set(class_names))
        text_features = self.create_text_prompts(unique_classes)

        # 为每个图像匹配对应的文本特征
        ok_text_feats = []
        ng_text_feats = []
        for class_name in class_names:
            idx = unique_classes.index(class_name)
            ok_text_feats.append(text_features['ok'][idx])
            ng_text_feats.append(text_features['ng'][idx])

        ok_text_feats = torch.stack(ok_text_feats)  # [B, D]
        ng_text_feats = torch.stack(ng_text_feats)  # [B, D]

        # 计算相似度
        image_features_norm = F.normalize(image_features, p=2, dim=1)
        ok_text_norm = F.normalize(ok_text_feats, p=2, dim=1)
        ng_text_norm = F.normalize(ng_text_feats, p=2, dim=1)

        ok_similarity = (image_features_norm * ok_text_norm).sum(dim=1)
        ng_similarity = (image_features_norm * ng_text_norm).sum(dim=1)

        # 分类决策
        logits = torch.stack([ok_similarity, ng_similarity], dim=1)
        pred_labels = torch.argmax(logits, dim=1)

        # 生成mask (对预测为NG的样本)
        pred_masks = torch.zeros(B, 1, H, W, device=images.device)
        if self.seg_head is not None:
            all_masks = self.seg_head(image_features, (H, W))
            # 只保留预测为NG的mask
            ng_indices = (pred_labels == 1)
            pred_masks[ng_indices] = all_masks[ng_indices]

        return {
            'pred_labels': pred_labels,
            'pred_masks': pred_masks,
            'pred_logits': logits
        }

    def forward(self, images, *args, **kwargs):
        """自动选择模式"""
        if 'class_names' in kwargs and 'labels' not in kwargs:
            return self.forward_zeroshot(images, **kwargs)
        else:
            return self.forward_train(images, *args, **kwargs)


def build_zeroshot_model(config: Dict) -> ZeroShotAnomalyDetector:
    """构建zero-shot模型"""
    model = ZeroShotAnomalyDetector(
        clip_model=config.get('clip_model', 'openai/clip-vit-large-patch14'),
        use_universal_seg=config.get('use_universal_seg', True)
    )
    return model


if __name__ == '__main__':
    # 测试
    print("Testing Zero-shot Anomaly Detector...")

    if not CLIP_AVAILABLE:
        print("CLIP not available, skipping test")
        exit(0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = ZeroShotAnomalyDetector().to(device)

    # 测试训练模式
    print("\n1. Testing training mode...")
    images = torch.randn(4, 3, 224, 224).to(device)
    labels = torch.tensor([0, 0, 1, 1]).to(device)
    masks = torch.rand(4, 1, 224, 224).to(device)

    outputs = model.forward_train(images, labels, masks)
    print(f"Pred masks shape: {outputs['pred_masks'].shape}")
    print(f"Seg loss: {outputs['losses']['seg_loss'].item():.4f}")

    # 测试zero-shot模式
    print("\n2. Testing zero-shot mode...")
    class_names = ['audio_jack_socket', 'audio_jack_socket', 'battery', 'battery']

    with torch.no_grad():
        outputs = model.forward_zeroshot(images, class_names)
    print(f"Pred labels: {outputs['pred_labels']}")
    print(f"Pred masks shape: {outputs['pred_masks'].shape}")

    print("\n✓ Model test passed!")
