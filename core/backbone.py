"""
DINOv2 Backbone
使用 timm 库加载预训练权重
"""

import torch
import torch.nn as nn
import timm


class DinoBackbone(nn.Module):
    """DINOv2 Backbone"""

    def __init__(self, model_name='vit_large_patch14_dinov2.lvd142m', pretrained=True, freeze_backbone=False, img_size=448):
        """
        Args:
            model_name: timm 模型名称（DINOv2）
            pretrained: 是否加载预训练权重
            freeze_backbone: 是否冻结 backbone 参数（训练初期可能需要）
            img_size: 输入图像大小（DINOv2 预训练是 518，会自动插值位置编码适应其他尺寸）
        """
        super().__init__()

        # 加载 DINOv2 模型
        # timm 中的 DINOv2 模型: vit_large_patch14_dinov2.lvd142m
        # 注意：DINOv2 预训练是 518×518，通过 img_size 参数会自动插值位置编码
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # 移除分类头
            global_pool='',  # 不使用全局池化，保留 patch tokens
            img_size=img_size,  # 指定输入尺寸，自动插值位置编码
            dynamic_img_size=True  # 启用动态输入尺寸支持
        )

        # 获取特征维度
        self.embed_dim = self.model.embed_dim  # ViT-L: 1024
        self.patch_size = self.model.patch_embed.patch_size[0]  # DINOv2: 14

        if freeze_backbone:
            self.freeze()

    def freeze(self):
        """冻结 backbone 参数"""
        for param in self.model.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """解冻 backbone 参数"""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像

        Returns:
            patch_tokens: (B, N, C) patch-level 特征，N = (H/patch_size) * (W/patch_size)
            cls_token: (B, C) CLS token
        """
        # 使用 timm 的标准接口提取特征
        # forward_features 返回所有 tokens: [CLS, patch1, patch2, ..., patchN]
        features = self.model.forward_features(x)  # (B, N+1, C)

        # 分离 CLS token 和 patch tokens
        cls_token = features[:, 0]  # (B, C)
        patch_tokens = features[:, 1:]  # (B, N, C)

        return patch_tokens, cls_token

    def get_patch_grid_size(self, img_size):
        """
        计算 patch grid 的大小

        Args:
            img_size: 输入图像大小 (H, W) 或 int

        Returns:
            (h, w): patch grid 的高和宽
        """
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        h = img_size[0] // self.patch_size
        w = img_size[1] // self.patch_size
        return h, w


if __name__ == '__main__':
    # 测试 backbone
    model = DinoBackbone(pretrained=False)
    print(f"Embed dim: {model.embed_dim}")
    print(f"Patch size: {model.patch_size}")

    # 测试前向传播
    x = torch.randn(2, 3, 448, 448)
    patch_tokens, cls_token = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Patch tokens shape: {patch_tokens.shape}")  # (2, 784, 1024)
    print(f"CLS token shape: {cls_token.shape}")  # (2, 1024)

    h, w = model.get_patch_grid_size(448)
    print(f"Patch grid size: {h} x {w}")  # 28 x 28
