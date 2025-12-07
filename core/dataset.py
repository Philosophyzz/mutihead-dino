"""
Real-IAD Dataset for training and inference
"""

import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import numpy as np


class RealIADDataset(Dataset):
    """Real-IAD 训练数据集"""

    def __init__(self, meta_file, data_root, split='train', img_size=448, augment=True):
        """
        Args:
            meta_file: 元数据 JSON 文件路径（train_meta.json）
            data_root: 数据根目录
            split: 'train' or 'val'
            img_size: 输入图像大小（必须能被 16 整除）
            augment: 是否使用数据增强
        """
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = img_size
        self.augment = augment and (split == 'train')

        # 加载元数据
        with open(meta_file, 'r') as f:
            meta_data = json.load(f)

        self.samples = meta_data[split]

        # 数据变换
        if self.augment:
            self.img_transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.img_transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        self.mask_transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 加载图像
        img_path = self.data_root / sample['img_path']
        image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image.size

        # 加载掩码
        if sample['mask_path']:
            mask_path = self.data_root / sample['mask_path']
            mask = Image.open(mask_path).convert('L')
        else:
            # 如果没有 mask（OK 样本可能没有），创建全 0 mask
            mask = Image.new('L', image.size, 0)

        # 应用变换
        if self.augment:
            # 对图像和 mask 使用相同的随机种子
            seed = torch.randint(0, 2**32, (1,)).item()
            torch.manual_seed(seed)
            image = self.img_transform(image)
            torch.manual_seed(seed)
            mask = self.mask_transform(mask)
        else:
            image = self.img_transform(image)
            mask = self.mask_transform(mask)

        # 二值化 mask（阈值 0.5）
        mask = (mask > 0.5).float()

        # 图像级标签
        anomaly_label = 1 if sample['anomaly'] == 'NG' else 0

        return {
            'image': image,
            'mask': mask,
            'anomaly': anomaly_label,
            'cls_name': sample['cls_name'],
            'specie_name': sample['specie_name'],
            'img_path': sample['img_path']
        }


class FewShotSupportSet:
    """Few-shot 推理时的支撑集"""

    def __init__(self, test_meta_file, data_root, img_size=448, max_shots=8):
        """
        Args:
            test_meta_file: 测试集元数据文件
            data_root: 数据根目录
            img_size: 输入图像大小
            max_shots: 每个类最多使用的 OK 样本数量
        """
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.max_shots = max_shots

        # 加载测试集元数据
        with open(test_meta_file, 'r') as f:
            test_data = json.load(f)

        # 按类别组织 OK 样本（根据路径判断，不用 specie_name）
        self.support_sets = {}
        for cls_name, samples in test_data['test'].items():
            # 使用路径判断：路径中包含 /OK/ 的才是正常样本
            ok_samples = [s for s in samples if '/OK/' in s['img_path']]
            # 限制数量（最多 max_shots 个）
            ok_samples = ok_samples[:max_shots]
            self.support_sets[cls_name] = ok_samples

        # 图像变换（不使用数据增强）
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def get_support_images(self, cls_name):
        """
        获取指定类别的支撑集图像

        Returns:
            images: Tensor of shape (N, 3, H, W)
            img_paths: List of image paths
        """
        samples = self.support_sets.get(cls_name, [])
        if not samples:
            raise ValueError(f"No support samples for class {cls_name}")

        images = []
        img_paths = []

        for sample in samples:
            img_path = self.data_root / sample['img_path']
            image = Image.open(img_path).convert('RGB')
            image = self.img_transform(image)
            images.append(image)
            img_paths.append(sample['img_path'])

        images = torch.stack(images)
        return images, img_paths

    def get_all_classes(self):
        """获取所有类别名称"""
        return list(self.support_sets.keys())


class TestDataset(Dataset):
    """测试数据集"""

    def __init__(self, test_meta_file, data_root, img_size=448):
        """
        Args:
            test_meta_file: 测试集元数据文件
            data_root: 数据根目录
            img_size: 输入图像大小
        """
        self.data_root = Path(data_root)
        self.img_size = img_size

        # 加载测试集元数据
        with open(test_meta_file, 'r') as f:
            test_data = json.load(f)

        # 展平所有测试样本
        self.samples = []
        for cls_name, samples in test_data['test'].items():
            self.samples.extend(samples)

        # 图像变换
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 加载图像
        img_path = self.data_root / sample['img_path']
        image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image.size  # PIL size = (W, H)
        image = self.img_transform(image)

        return {
            'image': image,
            'cls_name': sample['cls_name'],
            'specie_name': sample['specie_name'],
            'img_path': sample['img_path'],
            'orig_size': (orig_h, orig_w)  # (H, W)
        }
