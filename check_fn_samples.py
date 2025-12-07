"""
检查图像级假阴性（FN）样本的mask情况
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image


def main():
    # 加载推理结果
    with open('./outputs/fewshot_inference/inference_results.json', 'r') as f:
        results = json.load(f)

    data_root = Path('./data')

    # 找出所有图像级FN样本（真实NG，预测OK）
    fn_samples = []
    for result in results:
        if '/NG/' in result['img_path'] and result['anomaly'] == 0:
            fn_samples.append(result)

    print("=" * 60)
    print(f"图像级假阴性（FN）样本: {len(fn_samples)}")
    print("=" * 60)

    # 按类别分组
    cls_fn = {}
    for sample in fn_samples:
        cls_name = sample['cls_name']
        if cls_name not in cls_fn:
            cls_fn[cls_name] = []
        cls_fn[cls_name].append(sample)

    # 检查每个类别的FN样本
    for cls_name in sorted(cls_fn.keys()):
        samples = cls_fn[cls_name]
        print(f"\n{cls_name}: {len(samples)} 个FN样本")

        empty_masks = 0
        non_empty_masks = 0
        mask_not_found = 0

        for sample in samples:
            img_path = sample['img_path']

            # 加载真实mask
            true_mask_path = data_root / img_path.replace('.png', '_mask.png')
            if not true_mask_path.exists():
                img_file = data_root / img_path
                true_mask_path = img_file.parent / f"{img_file.stem}_mask.png"

            if not true_mask_path.exists():
                mask_not_found += 1
                continue

            # 检查mask是否为空
            mask = np.array(Image.open(true_mask_path).convert('L'))
            if np.max(mask) == 0:
                empty_masks += 1
            else:
                non_empty_masks += 1
                # 打印非空mask的样本
                anomaly_pixels = np.sum(mask > 128)
                print(f"  ⚠️ {img_path}")
                print(f"     异常像素数: {anomaly_pixels:,}")

        print(f"  - 空mask: {empty_masks}")
        print(f"  - 非空mask: {non_empty_masks}")
        if mask_not_found > 0:
            print(f"  - Mask未找到: {mask_not_found}")

    print("\n" + "=" * 60)
    print("总结:")
    print("=" * 60)

    total_empty = sum(1 for sample in fn_samples
                     if np.max(np.array(Image.open(
                         data_root / sample['img_path'].replace('.png', '_mask.png')
                     ).convert('L'))) == 0)

    print(f"总FN样本: {len(fn_samples)}")
    print(f"空mask的FN: {total_empty}")
    print(f"非空mask的FN: {len(fn_samples) - total_empty}")
    print("\n说明:")
    print("- '空mask'的FN样本：虽然路径在/NG/下，但mask是全0，不影响像素级指标")
    print("- '非空mask'的FN样本：真正的漏检，会导致像素级Recall下降")


if __name__ == '__main__':
    main()
