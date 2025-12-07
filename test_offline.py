"""
测试离线加载 DINOv2 模型
"""

import os
import timm

# 强制离线模式
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

print("=" * 60)
print("测试离线加载 DINOv2 模型")
print("=" * 60)

try:
    print("\n开始加载模型（离线模式）...")

    model = timm.create_model(
        'vit_large_patch14_dinov2.lvd142m',
        pretrained=True,
        num_classes=0,
        global_pool='',
        img_size=448,
        dynamic_img_size=True
    )

    print("✅ 模型加载成功（离线模式）！")
    print(f"  - 特征维度: {model.embed_dim}")
    print(f"  - Patch 大小: {model.patch_embed.patch_size[0]}")

    # 测试前向传播
    import torch
    x = torch.randn(1, 3, 448, 448)
    with torch.no_grad():
        features = model.forward_features(x)

    print(f"  - 前向传播成功: {features.shape}")
    print("\n" + "=" * 60)
    print("✅ 离线加载测试通过！可以开始训练了")
    print("=" * 60)

except Exception as e:
    print(f"\n❌ 离线加载失败: {e}")
    print("\n建议:")
    print("  1. 检查模型缓存: ls ~/.cache/huggingface/hub/")
    print("  2. 重新下载模型: python3 download_model.py")
    exit(1)
