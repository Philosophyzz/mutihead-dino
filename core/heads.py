"""
分割头、原型度量头、图像级分类头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
import numpy as np


class SegHead(nn.Module):
    """像素级分割头：从 patch tokens 生成 anomaly mask"""

    def __init__(self, in_dim=1024, hidden_dim=512, patch_size=16, img_size=448):
        """
        Args:
            in_dim: patch token 的特征维度（DINOv3-L: 1024）
            hidden_dim: 隐藏层维度
            patch_size: patch 大小（16）
            img_size: 输入图像大小
        """
        super().__init__()

        self.in_dim = in_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.grid_size = img_size // patch_size  # 28 for 448x448

        # 卷积层：从 patch tokens 生成 anomaly logits
        self.conv1 = nn.Conv2d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(hidden_dim // 2)
        self.conv3 = nn.Conv2d(hidden_dim // 2, 1, kernel_size=1)

        # 上采样层：将低分辨率 logits 上采样到原始图像大小
        self.upsample = nn.Upsample(size=(img_size, img_size), mode='bilinear', align_corners=False)

    def forward(self, patch_tokens):
        """
        Args:
            patch_tokens: (B, N, C) patch-level 特征

        Returns:
            seg_logits: (B, 1, H, W) 像素级 anomaly logits
            seg_probs: (B, 1, H, W) 像素级 anomaly 概率
        """
        B, N, C = patch_tokens.shape
        h = w = self.grid_size

        # Reshape to spatial layout
        x = patch_tokens.transpose(1, 2).reshape(B, C, h, w)  # (B, C, h, w)

        # 卷积层
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)  # (B, 1, h, w)

        # 上采样到原始图像大小
        seg_logits = self.upsample(x)  # (B, 1, H, W)
        seg_probs = torch.sigmoid(seg_logits)

        return seg_logits, seg_probs


class ProtoHead(nn.Module):
    """
    原型度量头：
    - 训练阶段：维护全局 Normal prototypes
    - 推理阶段：使用 few-shot OK 样本构建类特定 prototypes
    """

    def __init__(self, in_dim=1024, num_prototypes=10, temperature=0.1):
        """
        Args:
            in_dim: patch token 的特征维度
            num_prototypes: 全局原型数量（训练用）
            temperature: 温度系数（用于软化距离）
        """
        super().__init__()

        self.in_dim = in_dim
        self.num_prototypes = num_prototypes
        self.temperature = temperature

        # 全局原型（可学习参数，训练阶段使用）
        self.global_prototypes = nn.Parameter(torch.randn(num_prototypes, in_dim))
        nn.init.kaiming_normal_(self.global_prototypes)

        # Few-shot 原型（推理阶段动态设置，不参与梯度）
        self.register_buffer('fewshot_prototypes', torch.zeros(1, in_dim))
        self.use_fewshot = False

    def set_fewshot_prototypes(self, prototypes):
        """
        设置 few-shot 原型（推理阶段）

        Args:
            prototypes: (K, C) K 个原型向量
        """
        self.fewshot_prototypes = prototypes
        self.use_fewshot = True

    def reset_to_global(self):
        """重置为全局原型（训练阶段）"""
        self.use_fewshot = False

    def compute_distance_map(self, patch_tokens):
        """
        计算 patch tokens 到原型的距离

        Args:
            patch_tokens: (B, N, C)

        Returns:
            dist_map: (B, N) 每个 patch 到最近原型的距离
            proto_assign: (B, N) 每个 patch 分配到的原型索引
        """
        B, N, C = patch_tokens.shape

        # 归一化特征
        patch_tokens_norm = F.normalize(patch_tokens, p=2, dim=-1)  # (B, N, C)

        # 选择使用的原型
        if self.use_fewshot:
            prototypes = self.fewshot_prototypes  # (K, C)
        else:
            prototypes = self.global_prototypes  # (K, C)

        prototypes_norm = F.normalize(prototypes, p=2, dim=-1)  # (K, C)

        # 计算余弦相似度
        similarity = torch.matmul(patch_tokens_norm, prototypes_norm.T)  # (B, N, K)

        # 距离 = 1 - 相似度
        distance = 1.0 - similarity  # (B, N, K)

        # 找到最近的原型
        dist_map, proto_assign = distance.min(dim=-1)  # (B, N), (B, N)

        return dist_map, proto_assign

    def forward(self, patch_tokens, img_size=448, patch_size=16, return_map=False):
        """
        Args:
            patch_tokens: (B, N, C)
            img_size: 图像大小
            patch_size: patch 大小
            return_map: 是否返回上采样的距离图（推理时使用）

        Returns:
            proto_dist_map: (B, 1, H, W) 原型距离图（仅当 return_map=True）
            patch_dist: (B, N) 每个 patch 到最近原型的距离
        """
        B, N, C = patch_tokens.shape

        # 计算距离
        patch_dist, _ = self.compute_distance_map(patch_tokens)  # (B, N)

        # 仅在需要时计算上采样的距离图
        if return_map:
            h = w = img_size // patch_size
            # Reshape 为空间布局
            dist_spatial = patch_dist.reshape(B, 1, h, w)  # (B, 1, h, w)

            # 上采样到图像大小
            proto_dist_map = F.interpolate(
                dist_spatial,
                size=(img_size, img_size),
                mode='bilinear',
                align_corners=False
            )  # (B, 1, H, W)

            return proto_dist_map, patch_dist
        else:
            return None, patch_dist


class ImageHead(nn.Module):
    """图像级异常评分头"""

    def __init__(self, in_dim=1024):
        """
        Args:
            in_dim: CLS token 或聚合特征的维度
        """
        super().__init__()

        # 简单的 MLP
        self.fc = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(in_dim // 2, 1)
        )

    def forward(self, cls_token):
        """
        Args:
            cls_token: (B, C) CLS token 或聚合特征

        Returns:
            img_logits: (B, 1) 图像级 anomaly logits
            img_probs: (B, 1) 图像级 anomaly 概率
        """
        img_logits = self.fc(cls_token)  # (B, 1)
        img_probs = torch.sigmoid(img_logits)
        return img_logits, img_probs


class FewShotProtoBuilder:
    """Few-shot 原型构建器（推理阶段使用）"""

    @staticmethod
    def build_prototypes(support_features, method='mean', n_clusters=5):
        """
        从支撑集特征构建原型

        Args:
            support_features: (N, C) 支撑集的 patch 特征（来自多张 OK 图像）
            method: 'mean' | 'kmeans'
            n_clusters: KMeans 聚类数（method='kmeans' 时使用）

        Returns:
            prototypes: (K, C) K 个原型向量
        """
        if method == 'mean':
            # 简单平均作为单个原型
            prototype = support_features.mean(dim=0, keepdim=True)  # (1, C)
            return prototype

        elif method == 'kmeans':
            # 使用 KMeans 聚类
            features_np = support_features.cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(features_np)
            prototypes = torch.from_numpy(kmeans.cluster_centers_).to(support_features.device)
            return prototypes

        else:
            raise ValueError(f"Unknown method: {method}")


if __name__ == '__main__':
    # 测试 SegHead
    print("Testing SegHead...")
    seg_head = SegHead(in_dim=1024, hidden_dim=512, patch_size=16, img_size=448)
    patch_tokens = torch.randn(2, 784, 1024)  # (B, N, C)
    seg_logits, seg_probs = seg_head(patch_tokens)
    print(f"Seg logits shape: {seg_logits.shape}")  # (2, 1, 448, 448)
    print(f"Seg probs shape: {seg_probs.shape}")    # (2, 1, 448, 448)

    # 测试 ProtoHead
    print("\nTesting ProtoHead...")
    proto_head = ProtoHead(in_dim=1024, num_prototypes=10)
    proto_dist_map, patch_dist = proto_head(patch_tokens, img_size=448, patch_size=16)
    print(f"Proto dist map shape: {proto_dist_map.shape}")  # (2, 1, 448, 448)
    print(f"Patch dist shape: {patch_dist.shape}")          # (2, 784)

    # 测试 ImageHead
    print("\nTesting ImageHead...")
    image_head = ImageHead(in_dim=1024)
    cls_token = torch.randn(2, 1024)
    img_logits, img_probs = image_head(cls_token)
    print(f"Image logits shape: {img_logits.shape}")  # (2, 1)
    print(f"Image probs shape: {img_probs.shape}")    # (2, 1)
