"""
Few-shot 推理脚本
使用训练好的模型对测试集进行推理，每个类最多使用 8 个 OK 样本作为支撑集
"""

import os
import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from core.model import FewShotAnomalyModel
from core.dataset import FewShotSupportSet, TestDataset
from core.heads import FewShotProtoBuilder


class FewShotInference:
    """Few-shot 推理器"""

    def __init__(
        self,
        model,
        support_set,
        device,
        data_root,
        proto_method='mean',
        n_clusters=5,
        fusion_weight=0.5,
        pixel_thresh=0.5
    ):
        """
        Args:
            model: 训练好的模型
            support_set: FewShotSupportSet 实例
            device: 设备
            data_root: 原始数据根目录，用于将 mask 保存到原图同目录
            proto_method: 原型构建方法 ('mean' or 'kmeans')
            n_clusters: KMeans 聚类数
            fusion_weight: 分割头和原型距离的融合权重
            pixel_thresh: 像素级阈值
        """
        self.model = model
        self.support_set = support_set
        self.device = device
        self.data_root = Path(data_root)
        self.proto_method = proto_method
        self.n_clusters = n_clusters
        self.fusion_weight = fusion_weight
        self.pixel_thresh = pixel_thresh

        # 类别特定的图像级阈值（基于错误分析优化）
        self.class_thresholds = {
            'mouse_socket': 0.65,         # 33 FP → 提高阈值减少误报
            'audio_jack_socket': 0.60,    # 25 FP → 提高阈值减少误报
            'connector': 0.55,            # 7 FP → 稍微提高减少误报
            'chip-inductor': 0.40,        # 22 FN → 降低阈值减少漏检
            'flower_copper_shape': 0.45,  # 20 FN → 降低阈值减少漏检
            # 其他类别使用默认阈值 0.5
        }

        # 为每个类构建原型
        self.class_prototypes = {}
        self._build_all_prototypes()

    def _build_all_prototypes(self):
        """为所有类构建原型"""
        print("Building prototypes for all classes...")
        self.model.eval()

        for cls_name in tqdm(self.support_set.get_all_classes()):
            # 获取支撑集图像
            support_images, _ = self.support_set.get_support_images(cls_name)
            support_images = support_images.to(self.device)

            # 提取特征
            with torch.no_grad():
                patch_tokens, _ = self.model.extract_features(support_images)
                # patch_tokens: (N, num_patches, C)

                # 展平所有 patch tokens
                all_patches = patch_tokens.reshape(-1, patch_tokens.size(-1))  # (N*num_patches, C)

                # 构建原型
                prototypes = FewShotProtoBuilder.build_prototypes(
                    all_patches,
                    method=self.proto_method,
                    n_clusters=self.n_clusters
                )

                self.class_prototypes[cls_name] = prototypes

        print(f"Prototypes built for {len(self.class_prototypes)} classes")

    def infer_single_image(self, image, cls_name):
        """
        对单张图像进行推理

        Args:
            image: (1, 3, H, W) 输入图像
            cls_name: 类别名称

        Returns:
            result: dict 包含所有结果
        """
        self.model.eval()

        # 设置该类的原型
        prototypes = self.class_prototypes[cls_name]
        self.model.proto_head.set_fewshot_prototypes(prototypes)

        # 前向传播（推理模式，返回完整特征）
        with torch.no_grad():
            outputs = self.model(image, return_features=True)

            # 融合分割头和原型距离
            seg_probs = outputs['seg_probs']  # (1, 1, H, W)
            proto_dist = outputs['proto_dist_map']  # (1, 1, H, W)

            # 归一化原型距离到 [0, 1]
            proto_dist_norm = (proto_dist - proto_dist.min()) / (proto_dist.max() - proto_dist.min() + 1e-6)

            # 融合：final_score = seg_probs * w + proto_dist * (1-w)
            final_score = seg_probs * self.fusion_weight + proto_dist_norm * (1 - self.fusion_weight)

            # 图像级预测
            img_probs = outputs['img_probs'].item()

            # 像素级预测（可配置阈值，默认 0.5）
            mask_pred = (final_score > self.pixel_thresh).float()

        # 使用类别特定阈值
        threshold = self.class_thresholds.get(cls_name, 0.5)

        return {
            'seg_probs': seg_probs[0, 0].cpu().numpy(),
            'proto_dist': proto_dist[0, 0].cpu().numpy(),
            'final_score': final_score[0, 0].cpu().numpy(),
            'mask_pred': mask_pred[0, 0].cpu().numpy(),
            'img_probs': img_probs,
            'anomaly_pred': 1 if img_probs > threshold else 0  # 0=正常, 1=异常
        }

    def infer_dataset(self, test_loader, output_dir):
        """
        对整个测试集进行推理

        Args:
            test_loader: 测试数据加载器
            output_dir: 输出目录

        Returns:
            results: 所有测试样本的结果列表
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []

        for batch in tqdm(test_loader, desc="Inference"):
            images = batch['image'].to(self.device)
            cls_names = batch['cls_name']
            specie_names = batch['specie_name']
            img_paths = batch['img_path']
            orig_sizes = batch['orig_size']

            def _get_orig_hw(orig_sizes, idx):
                """兼容 DataLoader collate 后的多种形态，取出单样本的 (H, W)。"""
                # 形如 Tensor[B,2]
                if isinstance(orig_sizes, torch.Tensor):
                    h, w = map(int, orig_sizes[idx].tolist())
                    return h, w
                # 形如 (tensor([H,...]), tensor([W,...]))
                if isinstance(orig_sizes, (list, tuple)) and len(orig_sizes) == 2 and all(
                    isinstance(x, torch.Tensor) for x in orig_sizes
                ):
                    h = int(orig_sizes[0][idx].item())
                    w = int(orig_sizes[1][idx].item())
                    return h, w
                # 普通 list/tuple of (H, W)
                entry = orig_sizes[idx]
                if isinstance(entry, torch.Tensor):
                    vals = entry.tolist()
                    if len(vals) == 2:
                        h, w = map(int, vals)
                        return h, w
                    if len(vals) == 1 and len(orig_sizes) >= 2:
                        # fallback: treat outer as (h_list, w_list)
                        h = int(orig_sizes[0][idx])
                        w = int(orig_sizes[1][idx])
                        return h, w
                if isinstance(entry, (list, tuple)) and len(entry) == 2:
                    h, w = entry
                    return int(h), int(w)
                # 最后兜底，返回方形
                return int(entry), int(entry)

            # 逐个处理（因为不同类别需要不同的原型）
            for i in range(len(images)):
                image = images[i:i+1]
                cls_name = cls_names[i]
                specie_name = specie_names[i]
                img_path = img_paths[i]

                # 推理
                result = self.infer_single_image(image, cls_name)

                # 根据预测结果决定是否保存掩码
                if result['anomaly_pred'] == 1:
                    # 预测为异常，保存掩码到原图所在目录
                    orig_img_path = self.data_root / img_path
                    # 保存为 _mask.png 格式
                    mask_save_path = orig_img_path.with_name(orig_img_path.stem + "_mask.png")
                    mask_save_path.parent.mkdir(parents=True, exist_ok=True)
                    mask_img = (result['mask_pred'] * 255).astype(np.uint8)

                    # 还原到原始分辨率，确保与原图对齐
                    orig_h, orig_w = _get_orig_hw(orig_sizes, i)
                    mask_pil = Image.fromarray(mask_img).resize((orig_w, orig_h), resample=Image.NEAREST)
                    mask_pil.save(mask_save_path)
                    # 记录相对于数据根目录的相对路径，便于下游使用
                    try:
                        mask_path_value = str(mask_save_path.relative_to(self.data_root))
                    except ValueError:
                        mask_path_value = str(mask_save_path)
                else:
                    # 预测为正常，mask_path设为null
                    mask_path_value = None

                # 记录结果
                results.append({
                    'img_path': img_path,
                    'cls_name': cls_name,
                    'specie_name': specie_name,
                    'anomaly': result['anomaly_pred'],  # 0 or 1
                    'img_probs': result['img_probs'],
                    'mask_path': mask_path_value  # null or path
                })

        # 保存结果
        results_file = output_dir / 'inference_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {results_file}")

        # 生成 meta_result.json（按类别分组，和原始meta.json格式一致）
        meta_result = {'test': {}}
        for result in results:
            cls_name = result['cls_name']
            if cls_name not in meta_result['test']:
                meta_result['test'][cls_name] = []

            meta_result['test'][cls_name].append({
                'img_path': result['img_path'],
                'mask_path': result['mask_path'],
                'cls_name': result['cls_name'],
                'specie_name': result['specie_name'],
                'anomaly': result['anomaly']
            })

        meta_result_file = output_dir / 'meta_result.json'
        with open(meta_result_file, 'w', encoding='utf-8') as f:
            json.dump(meta_result, f, indent=2, ensure_ascii=False)

        print(f"Meta result saved to {meta_result_file}")
        return results


def main():
    parser = argparse.ArgumentParser()

    # 模型参数
    parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    parser.add_argument('--backbone', type=str, default='vit_large_patch14_dinov2.lvd142m')
    parser.add_argument('--num_prototypes', type=int, default=10)
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--hidden_dim', type=int, default=512)

    # 数据参数
    parser.add_argument('--data_root', type=str, default='./subset_data')
    parser.add_argument('--test_meta', type=str, default='./subset_data/meta.json')
    parser.add_argument('--max_shots', type=int, default=8)

    # 推理参数
    parser.add_argument('--proto_method', type=str, default='mean', choices=['mean', 'kmeans'])
    parser.add_argument('--n_clusters', type=int, default=5)
    parser.add_argument('--fusion_weight', type=float, default=0.5)
    parser.add_argument('--pixel_thresh', type=float, default=0.5, help='像素级阈值，用于生成 mask')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)

    # 输出
    parser.add_argument('--output_dir', type=str, default='./outputs/fewshot_inference')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型
    print("Loading model...")
    model = FewShotAnomalyModel(
        backbone_name=args.backbone,
        pretrained=False,
        freeze_backbone=False,
        num_prototypes=args.num_prototypes,
        img_size=args.img_size,
        hidden_dim=args.hidden_dim
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded from {args.checkpoint}")

    # 创建支撑集
    print("Creating support set...")
    support_set = FewShotSupportSet(
        test_meta_file=args.test_meta,
        data_root=args.data_root,
        img_size=args.img_size,
        max_shots=args.max_shots
    )
    print(f"Support set created with {len(support_set.get_all_classes())} classes")

    # 创建测试数据集
    test_dataset = TestDataset(
        test_meta_file=args.test_meta,
        data_root=args.data_root,
        img_size=args.img_size
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    print(f"Test dataset: {len(test_dataset)} samples")

    # 创建推理器
    print("Creating inference engine...")
    inference_engine = FewShotInference(
        model=model,
        support_set=support_set,
        device=device,
        data_root=args.data_root,
        proto_method=args.proto_method,
        n_clusters=args.n_clusters,
        fusion_weight=args.fusion_weight,
        pixel_thresh=args.pixel_thresh
    )

    # 推理
    print("Starting inference...")
    results = inference_engine.infer_dataset(test_loader, args.output_dir)

    # 统计
    print("\nInference completed!")
    print(f"Total samples: {len(results)}")

    ok_pred = sum(1 for r in results if r['anomaly'] == 0)
    ng_pred = sum(1 for r in results if r['anomaly'] == 1)
    print(f"Predicted OK (anomaly=0): {ok_pred}, NG (anomaly=1): {ng_pred}")


if __name__ == '__main__':
    main()
