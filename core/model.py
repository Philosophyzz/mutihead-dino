"""
完整的 Few-shot 工业异常检测模型
DINOv3 + SegHead + ProtoHead + ImageHead
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DinoBackbone
from .heads import SegHead, ProtoHead, ImageHead


class FewShotAnomalyModel(nn.Module):
    """Few-shot 工业异常检测模型"""

    def __init__(
        self,
        backbone_name='vit_large_patch16_224.dino',
        pretrained=True,
        freeze_backbone=True,
        num_prototypes=10,
        img_size=448,
        hidden_dim=512
    ):
        """
        Args:
            backbone_name: DINOv3 模型名称
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结 backbone（训练初期建议冻结）
            num_prototypes: 全局原型数量
            img_size: 输入图像大小
            hidden_dim: 分割头隐藏层维度
        """
        super().__init__()

        # Backbone
        self.backbone = DinoBackbone(
            model_name=backbone_name,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            img_size=img_size  # 传入图像大小以支持动态尺寸
        )

        embed_dim = self.backbone.embed_dim
        patch_size = self.backbone.patch_size

        # 分割头
        self.seg_head = SegHead(
            in_dim=embed_dim,
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            img_size=img_size
        )

        # 原型度量头
        self.proto_head = ProtoHead(
            in_dim=embed_dim,
            num_prototypes=num_prototypes
        )

        # 图像级分类头
        self.image_head = ImageHead(in_dim=embed_dim)

        self.img_size = img_size
        self.patch_size = patch_size

    def forward(self, x, return_features=False):
        """
        前向传播

        Args:
            x: (B, 3, H, W) 输入图像
            return_features: 是否返回额外的特征（推理时使用）

        Returns:
            outputs: dict 包含输出（训练时只返回必要的输出，避免 DDP 未使用参数警告）
        """
        # 提取特征
        patch_tokens, cls_token = self.backbone(x)  # (B, N, C), (B, C)

        # 分割头
        seg_logits, seg_probs = self.seg_head(patch_tokens)  # (B, 1, H, W)

        # 原型距离（训练时不计算距离图，只计算 patch 距离，避免未使用参数）
        proto_dist_map, patch_dist = self.proto_head(
            patch_tokens,
            img_size=self.img_size,
            patch_size=self.patch_size,
            return_map=return_features  # 只在推理时返回距离图
        )  # (B, 1, H, W) or None, (B, N)

        # 图像级分类
        img_logits, img_probs = self.image_head(cls_token)  # (B, 1)

        # 基础输出（训练时使用，只包含损失计算需要的）
        outputs = {
            'seg_logits': seg_logits,
            'seg_probs': seg_probs,
            'patch_dist': patch_dist,
            'img_logits': img_logits,
        }

        # 额外输出（推理时使用）
        if return_features:
            outputs.update({
                'img_probs': img_probs,
                'proto_dist_map': proto_dist_map,
                'patch_tokens': patch_tokens,
                'cls_token': cls_token
            })

        return outputs

    def freeze_backbone(self):
        """冻结 backbone"""
        self.backbone.freeze()

    def unfreeze_backbone(self):
        """解冻 backbone"""
        self.backbone.unfreeze()

    def extract_features(self, x):
        """
        仅提取特征（用于构建 few-shot prototypes）

        Args:
            x: (B, 3, H, W)

        Returns:
            patch_tokens: (B, N, C)
            cls_token: (B, C)
        """
        with torch.no_grad():
            patch_tokens, cls_token = self.backbone(x)
        return patch_tokens, cls_token


class AnomalyLoss(nn.Module):
    """
    异常检测损失函数
    L = λ_seg * L_seg + λ_img * L_img + λ_proto * L_proto
    """

    def __init__(
        self,
        lambda_seg=1.0,
        lambda_img=1.0,
        lambda_proto=0.5,
        use_dice=True
    ):
        """
        Args:
            lambda_seg: 分割损失权重
            lambda_img: 图像级损失权重
            lambda_proto: 原型损失权重
            use_dice: 是否使用 Dice Loss
        """
        super().__init__()

        self.lambda_seg = lambda_seg
        self.lambda_img = lambda_img
        self.lambda_proto = lambda_proto
        self.use_dice = use_dice

    def dice_loss(self, pred, target, smooth=1.0):
        """
        Dice Loss for segmentation

        Args:
            pred: (B, 1, H, W) 预测概率
            target: (B, 1, H, W) 目标 mask
        """
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

        return 1 - dice

    def bce_loss(self, logits, target):
        """Binary Cross Entropy Loss with Logits (safe for autocast)"""
        return F.binary_cross_entropy_with_logits(logits, target, reduction='mean')

    def proto_loss(self, patch_dist, anomaly_labels):
        """
        原型损失：正常样本的 patch 应该靠近原型

        Args:
            patch_dist: (B, N) 每个 patch 到最近原型的距离
            anomaly_labels: (B,) 图像级标签 (0: OK, 1: NG)
        """
        # 只对正常样本计算原型损失
        normal_mask = (anomaly_labels == 0).float()  # (B,)

        if normal_mask.sum() == 0:
            return torch.tensor(0.0, device=patch_dist.device)

        # 正常样本的 patch 距离应该尽可能小
        normal_dist = patch_dist * normal_mask.unsqueeze(1)  # (B, N)
        loss = normal_dist.sum() / (normal_mask.sum() * patch_dist.size(1) + 1e-6)

        return loss

    def forward(self, outputs, targets):
        """
        计算总损失

        Args:
            outputs: 模型输出 dict
            targets: 目标 dict，包含 'mask', 'anomaly'

        Returns:
            loss: 总损失
            loss_dict: 各项损失的字典
        """
        seg_logits = outputs['seg_logits']
        seg_probs = outputs['seg_probs']
        img_logits = outputs['img_logits']
        patch_dist = outputs['patch_dist']

        target_masks = targets['mask']  # (B, 1, H, W)
        target_anomaly = targets['anomaly']  # (B,)

        # 1. 分割损失
        # 使用 logits 计算 BCE（autocast 安全）
        loss_seg_bce = self.bce_loss(seg_logits, target_masks)

        if self.use_dice:
            # Dice loss 使用概率（autocast 安全）
            loss_seg_dice = self.dice_loss(seg_probs, target_masks)
            loss_seg = loss_seg_bce + loss_seg_dice
        else:
            loss_seg = loss_seg_bce

        # 2. 图像级损失
        target_anomaly_float = target_anomaly.float().unsqueeze(1)  # (B, 1)
        loss_img = F.binary_cross_entropy_with_logits(
            img_logits,
            target_anomaly_float,
            reduction='mean'
        )

        # 3. 原型损失
        loss_proto = self.proto_loss(patch_dist, target_anomaly)

        # 总损失
        loss = (
            self.lambda_seg * loss_seg +
            self.lambda_img * loss_img +
            self.lambda_proto * loss_proto
        )

        loss_dict = {
            'loss': loss.item(),
            'loss_seg': loss_seg.item(),
            'loss_img': loss_img.item(),
            'loss_proto': loss_proto.item()
        }

        return loss, loss_dict


if __name__ == '__main__':
    # 测试模型
    print("Testing FewShotAnomalyModel...")
    model = FewShotAnomalyModel(pretrained=False, freeze_backbone=False)

    # 前向传播
    x = torch.randn(2, 3, 448, 448)
    outputs = model(x)

    print("Outputs:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")

    # 测试损失函数
    print("\nTesting AnomalyLoss...")
    criterion = AnomalyLoss()

    targets = {
        'mask': torch.randint(0, 2, (2, 1, 448, 448)).float(),
        'anomaly': torch.tensor([0, 1])
    }

    loss, loss_dict = criterion(outputs, targets)
    print(f"Total loss: {loss.item():.4f}")
    print("Loss details:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value:.4f}")
