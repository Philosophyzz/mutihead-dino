"""
预下载 DINOv2 模型
避免训练时网络中断
"""

import timm
import torch


def download_dinov2():
    """下载 DINOv2 ViT-L/14 模型"""
    print("=" * 60)
    print("开始下载 DINOv2 模型...")
    print("=" * 60)

    model_name = 'vit_large_patch14_dinov2.lvd142m'

    try:
        print(f"\n模型名称: {model_name}")
        print("预计大小: ~1.1 GB")
        print("下载位置: ~/.cache/huggingface/hub/")
        print("\n开始下载...\n")

        # 下载模型（使用 448×448，会自动插值位置编码）
        model = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0,
            global_pool='',
            img_size=448,  # 指定我们实际使用的尺寸
            dynamic_img_size=True  # 启用动态尺寸支持
        )

        print("\n" + "=" * 60)
        print("✓ 模型下载成功！")
        print("=" * 60)

        # 显示模型信息
        print(f"\n模型信息:")
        print(f"  - 特征维度: {model.embed_dim}")
        print(f"  - Patch 大小: {model.patch_embed.patch_size[0]}")
        print(f"  - 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

        # 测试前向传播
        print(f"\n测试前向传播...")
        dummy_input = torch.randn(1, 3, 448, 448)
        with torch.no_grad():
            output = model.forward_features(dummy_input)
        print(f"✓ 前向传播成功！输出形状: {output.shape}")

        print("\n" + "=" * 60)
        print("✅ 模型已准备就绪，可以开始训练！")
        print("=" * 60)

        return True

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ 下载失败: {e}")
        print("=" * 60)
        print("\n建议:")
        print("  1. 检查网络连接")
        print("  2. 检查是否可以访问 HuggingFace")
        print("  3. 尝试使用代理或镜像")
        return False


if __name__ == '__main__':
    success = download_dinov2()
    exit(0 if success else 1)
