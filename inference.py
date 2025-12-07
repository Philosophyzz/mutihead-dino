#!/usr/bin/env python3
"""
Few-shot/Zero-shot异常检测推理脚本
"""

import os
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import cv2

sys.path.insert(0, str(Path(__file__).parent))

from models.fewshot_model import build_fewshot_model
from models.zeroshot_model import build_zeroshot_model
from datasets.dataset import AnomalyDataset, collate_fn
from torch.utils.data import DataLoader


class Inferencer:
    """推理器"""

    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 加载模型
        self.model, self.config = self._load_model(checkpoint_path)
        self.model.eval()

        print(f"✓ Model loaded from: {checkpoint_path}")
        print(f"  Device: {self.device}")
        print(f"  Model type: {self.config['model_type']}")

    def _load_model(self, checkpoint_path: str):
        """加载模型"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint['config']

        # 构建模型
        if config['model_type'] == 'fewshot':
            model = build_fewshot_model(config)
        elif config['model_type'] == 'zeroshot':
            model = build_zeroshot_model(config)
        else:
            raise ValueError(f"Unknown model type")

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()

        return model, config

    @torch.no_grad()
    def infer(
        self,
        test_loader: DataLoader,
        support_samples_per_class: int = 5
    ):
        """
        推理测试集

        Args:
            test_loader: 测试数据加载器
            support_samples_per_class: few-shot时每个类使用的support样本数
        """
        results = []

        # 对于few-shot,需要准备support set
        if self.config['model_type'] == 'fewshot':
            # 从训练集采样support samples
            support_set = self._prepare_support_set(support_samples_per_class)

        print(f"\nInferencing on test set...")
        for batch in tqdm(test_loader):
            images = batch['images'].to(self.device)
            class_names = batch['class_names']
            img_paths = batch['img_paths']

            B, _, H, W = images.shape

            # 推理
            if self.config['model_type'] == 'fewshot':
                # Few-shot: 使用support set
                support_images = support_set['images'].to(self.device)
                support_labels = support_set['labels'].to(self.device)

                outputs = self.model.forward_fewshot(
                    support_images=support_images,
                    support_labels=support_labels,
                    query_images=images
                )
            else:
                # Zero-shot
                outputs = self.model.forward_zeroshot(
                    images=images,
                    class_names=class_names
                )

            # 提取结果
            pred_labels = outputs['pred_labels'].cpu().numpy()
            pred_masks = outputs['pred_masks'].cpu().numpy()

            # 处理每个样本
            for i in range(B):
                # 读取原始图像尺寸
                img_full_path = Path(batch['data_root']) / img_paths[i] if 'data_root' in batch else Path(self.config['data_root']) / img_paths[i]
                original_img = Image.open(img_full_path)
                original_size = original_img.size  # (width, height)

                # 调整mask大小到原始图像尺寸
                mask = pred_masks[i, 0]  # [H, W]
                mask = (torch.sigmoid(torch.from_numpy(mask)).numpy() * 255).astype(np.uint8)
                mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_LINEAR)

                # 二值化
                _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

                results.append({
                    'img_path': img_paths[i],
                    'class_name': class_names[i],
                    'pred_label': int(pred_labels[i]),
                    'pred_mask': binary_mask,
                    'meta': batch['metas'][i] if 'metas' in batch else None,
                    'original_size': original_size
                })

        return results

    def _prepare_support_set(self, n_samples: int = 5):
        """
        准备 few-shot support set
        使用test数据中的OK样本(specie_name='OK')作为support samples
        """
        # 加载meta.json获取test中的OK样本
        with open(self.config['meta_path'], 'r', encoding='utf-8') as f:
            meta_data = json.load(f)

        # 收集所有test中的OK样本
        ok_samples = []
        for cls_name, samples in meta_data['test'].items():
            for sample in samples:
                if sample['specie_name'] == 'OK':
                    ok_samples.append({
                        'img_path': sample['img_path'],
                        'cls_name': cls_name
                    })

        # 随机选择n_samples个OK样本作为support set
        n_selected = min(n_samples, len(ok_samples))
        selected_indices = np.random.choice(len(ok_samples), n_selected, replace=False)

        support_images = []
        support_labels = []

        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize(tuple(self.config['image_size'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        data_root = Path(self.config['data_root'])

        for idx in selected_indices:
            sample = ok_samples[idx]
            img_path = data_root / sample['img_path']

            # 加载并处理图像
            image = Image.open(img_path).convert('RGB')
            image = transform(image)

            support_images.append(image)
            support_labels.append(0)  # OK样本标签为0

        support_images = torch.stack(support_images)
        support_labels = torch.tensor(support_labels)

        print(f"✓ Support set prepared: {n_selected} OK samples from test data")

        return {'images': support_images, 'labels': support_labels}


    def save_results(self, results, output_dir: str, data_root: str, meta_path: str):
        """保存结果：不修改原 meta.json，而是生成 meta_result.json"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        data_root = Path(data_root)

        # 加载原始 meta.json（保持不变）
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta_data = json.load(f)

        # 创建 meta_result 的深拷贝
        meta_result = json.loads(json.dumps(meta_data))  # 深拷贝避免修改原来的

        for result in tqdm(results, desc='Saving results'):
            if result['meta'] is None:
                continue

            meta_item = result['meta']
            img_path = meta_item['img_path']

            # 生成 mask 文件路径
            img_path_obj = Path(img_path)
            mask_filename = img_path_obj.stem + '_mask.png'
            mask_path = str(img_path_obj.parent / mask_filename)

            # 保存 mask 图片
            mask_full_path = data_root / mask_path
            mask_full_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result['pred_mask']).save(mask_full_path)

            # 更新 meta_result（不影响 meta.json）
            cls_name = result['class_name']
            for idx, item in enumerate(meta_result['test'][cls_name]):
                if item['img_path'] == img_path:
                    meta_result['test'][cls_name][idx]['anomaly'] = result['pred_label']
                    meta_result['test'][cls_name][idx]['mask_path'] = mask_path
                    break

        # 保存新的 meta_result.json
        result_meta_path = data_root / 'meta_result.json'
        with open(result_meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_result, f, indent=2, ensure_ascii=False)

        print(f"✓ Results saved:")
        print(f"  New meta_result.json written to: {result_meta_path}")
        print(f"  Mask files saved next to images")

        # 统计信息
        stats = self._compute_statistics(results)
        stats_path = output_dir / 'statistics.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"  Statistics: {stats_path}")


    def _compute_statistics(self, results):
        """计算统计"""
        stats = {
            'total': len(results),
            'anomalies': sum(1 for r in results if r['pred_label'] == 1),
            'per_class': {}
        }

        # 按类别统计
        class_results = {}
        for r in results:
            cls = r['class_name']
            if cls not in class_results:
                class_results[cls] = []
            class_results[cls].append(r)

        for cls, cls_results in class_results.items():
            anomalies = sum(1 for r in cls_results if r['pred_label'] == 1)
            stats['per_class'][cls] = {
                'total': len(cls_results),
                'anomalies': anomalies,
                'rate': anomalies / len(cls_results) if len(cls_results) > 0 else 0
            }

        return stats


def main():
    parser = argparse.ArgumentParser(description='Anomaly Detection Inference')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')
    parser.add_argument('--data_root', type=str, default='/home/xsuper/sxr/ml/data',
                        help='数据根目录')
    parser.add_argument('--meta_path', type=str, default='/home/xsuper/sxr/ml/data/meta.json',
                        help='meta.json路径')
    parser.add_argument('--output_dir', type=str, default='./outputs/inference',
                        help='输出目录')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--support_samples', type=int, default=5,
                        help='Few-shot时每类使用的support样本数')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'], help='设备')

    args = parser.parse_args()

    # 创建推理器
    inferencer = Inferencer(
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    # 所有类别
    all_classes = [
        'audio_jack_socket', 'battery', 'button_battery_holder',
        'chip-inductor', 'connector', 'flower_copper_shape',
        'gear', 'hex_plug', 'lock', 'mouse_socket',
        'pencil_sharpener', 'thyristor'
    ]

    # 创建测试数据加载器
    test_dataset = AnomalyDataset(
        data_root=args.data_root,
        class_names=all_classes,
        mode='test',
        meta_path=args.meta_path,
        image_size=tuple(inferencer.config['image_size']),
        augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    # 推理
    results = inferencer.infer(test_loader, support_samples_per_class=args.support_samples)

    # 保存结果
    inferencer.save_results(results, args.output_dir, args.data_root, args.meta_path)

    print("\n✓ Inference completed successfully!")


if __name__ == '__main__':
    main()
