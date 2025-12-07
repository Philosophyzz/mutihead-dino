"""
准备训练数据：从 data/ 目录扫描所有图像，排除 subset_data/meta.json 中的测试集
生成 train_meta.json
"""

import json
import os
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


def scan_data_directory(data_dir):
    """扫描 data 目录，获取所有图像和掩码"""
    data_dir = Path(data_dir)
    samples = []

    # 遍历所有类别
    for cls_dir in sorted(data_dir.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name in ['__pycache__', '.git']:
            continue

        cls_name = cls_dir.name

        # 遍历 OK 和 NG
        for status_dir in sorted(cls_dir.iterdir()):
            if not status_dir.is_dir():
                continue

            status = status_dir.name  # OK or NG

            # 处理 OK 样本
            if status == 'OK':
                for sample_dir in sorted(status_dir.iterdir()):
                    if not sample_dir.is_dir():
                        continue

                    # 查找所有图像文件（不包括 mask）
                    for img_file in sorted(sample_dir.glob('*.png')):
                        if '_mask' in img_file.name:
                            continue

                        # 构建相对路径
                        rel_path = img_file.relative_to(data_dir)

                        # 检查是否有对应的 mask（OK 样本也可能有 mask）
                        mask_file = img_file.parent / f"{img_file.stem}_mask.png"
                        mask_path = mask_file.relative_to(data_dir) if mask_file.exists() else ""

                        samples.append({
                            'img_path': str(rel_path),
                            'mask_path': str(mask_path),
                            'cls_name': cls_name,
                            'specie_name': 'OK',
                            'anomaly': 'OK'
                        })

            # 处理 NG 样本
            elif status == 'NG':
                for defect_dir in sorted(status_dir.iterdir()):
                    if not defect_dir.is_dir():
                        continue

                    defect_type = defect_dir.name

                    for sample_dir in sorted(defect_dir.iterdir()):
                        if not sample_dir.is_dir():
                            continue

                        # 查找所有图像文件（不包括 mask）
                        for img_file in sorted(sample_dir.glob('*.png')):
                            if '_mask' in img_file.name:
                                continue

                            # 构建相对路径
                            rel_path = img_file.relative_to(data_dir)

                            # NG 样本应该都有 mask
                            mask_file = img_file.parent / f"{img_file.stem}_mask.png"
                            mask_path = mask_file.relative_to(data_dir) if mask_file.exists() else ""

                            samples.append({
                                'img_path': str(rel_path),
                                'mask_path': str(mask_path),
                                'cls_name': cls_name,
                                'specie_name': defect_type,
                                'anomaly': 'NG'
                            })

    return samples


def load_test_set(test_meta_path):
    """加载测试集路径"""
    with open(test_meta_path, 'r') as f:
        test_data = json.load(f)

    # 收集所有测试集图像路径
    test_paths = set()
    for cls_name, samples in test_data['test'].items():
        for sample in samples:
            test_paths.add(sample['img_path'])

    return test_paths


def split_train_test(all_samples, test_paths):
    """根据测试集路径划分训练集和验证集"""
    train_samples = []
    val_samples = []

    for sample in all_samples:
        if sample['img_path'] in test_paths:
            # 属于测试集，不用于训练
            continue
        else:
            # 训练集，我们可以从中划分一部分作为验证集
            train_samples.append(sample)

    # 简单按类别划分验证集（每个类取 10% 作为验证）
    train_final = []
    val_final = []

    # 按类别分组
    cls_samples = defaultdict(list)
    for sample in train_samples:
        cls_samples[sample['cls_name']].append(sample)

    for cls_name, samples in cls_samples.items():
        # 按 OK/NG 分组
        ok_samples = [s for s in samples if s['anomaly'] == 'OK']
        ng_samples = [s for s in samples if s['anomaly'] == 'NG']

        # OK 样本：90% 训练，10% 验证
        ok_split = int(len(ok_samples) * 0.9)
        train_final.extend(ok_samples[:ok_split])
        val_final.extend(ok_samples[ok_split:])

        # NG 样本：90% 训练，10% 验证
        ng_split = int(len(ng_samples) * 0.9)
        train_final.extend(ng_samples[:ng_split])
        val_final.extend(ng_samples[ng_split:])

    return train_final, val_final


def main():
    # 路径配置
    data_dir = Path(__file__).parent / 'data'
    subset_meta = Path(__file__).parent / 'subset_data' / 'meta.json'
    output_file = Path(__file__).parent / 'train_meta.json'

    print("扫描 data 目录...")
    all_samples = scan_data_directory(data_dir)
    print(f"总共找到 {len(all_samples)} 个样本")

    print("加载测试集...")
    test_paths = load_test_set(subset_meta)
    print(f"测试集包含 {len(test_paths)} 个样本")

    print("划分训练集和验证集...")
    train_samples, val_samples = split_train_test(all_samples, test_paths)
    print(f"训练集: {len(train_samples)} 个样本")
    print(f"验证集: {len(val_samples)} 个样本")

    # 统计信息
    print("\n训练集统计:")
    train_cls_stat = defaultdict(lambda: {'OK': 0, 'NG': 0})
    for sample in train_samples:
        train_cls_stat[sample['cls_name']][sample['anomaly']] += 1

    for cls_name, stat in sorted(train_cls_stat.items()):
        print(f"  {cls_name}: OK={stat['OK']}, NG={stat['NG']}")

    print("\n验证集统计:")
    val_cls_stat = defaultdict(lambda: {'OK': 0, 'NG': 0})
    for sample in val_samples:
        val_cls_stat[sample['cls_name']][sample['anomaly']] += 1

    for cls_name, stat in sorted(val_cls_stat.items()):
        print(f"  {cls_name}: OK={stat['OK']}, NG={stat['NG']}")

    # 保存元数据
    output_data = {
        'train': train_samples,
        'val': val_samples
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n训练元数据已保存到: {output_file}")


if __name__ == '__main__':
    main()
