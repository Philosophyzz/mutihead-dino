#!/usr/bin/env python3
"""
验证测试结果的完整性和正确性
"""

import json
from pathlib import Path
from PIL import Image
import sys


def validate_results(data_root: str, meta_path: str):
    """验证测试结果"""
    data_root = Path(data_root)
    errors = []
    warnings = []

    print("=== Validating Test Results ===\n")

    # 1. 检查meta.json文件
    print("1. Checking meta.json...")
    if not Path(meta_path).exists():
        errors.append(f"meta.json not found: {meta_path}")
        return errors, warnings

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta_data = json.load(f)

    # 2. 统计信息
    total_samples = 0
    samples_with_anomaly = 0
    samples_with_mask_path = 0
    missing_mask_files = []
    wrong_size_masks = []

    print("2. Checking all samples...")

    for cls_name, samples in meta_data['test'].items():
        print(f"   Checking class: {cls_name} ({len(samples)} samples)")

        for idx, sample in enumerate(samples):
            total_samples += 1
            img_path = sample['img_path']

            # 检查anomaly字段
            if sample.get('anomaly') == '':
                errors.append(f"Missing anomaly value: {img_path}")
            elif sample.get('anomaly') not in [0, 1, '0', '1']:
                errors.append(f"Invalid anomaly value '{sample.get('anomaly')}': {img_path}")
            else:
                samples_with_anomaly += 1

            # 检查mask_path字段
            mask_path = sample.get('mask_path', '')
            if mask_path == '':
                errors.append(f"Missing mask_path: {img_path}")
            else:
                samples_with_mask_path += 1

                # 检查mask文件是否存在
                full_mask_path = data_root / mask_path
                if not full_mask_path.exists():
                    missing_mask_files.append(mask_path)
                else:
                    # 检查mask尺寸
                    try:
                        mask_img = Image.open(full_mask_path)
                        if mask_img.size != (1604, 1604):
                            wrong_size_masks.append({
                                'path': mask_path,
                                'size': mask_img.size
                            })
                    except Exception as e:
                        errors.append(f"Cannot read mask {mask_path}: {e}")

                # 检查mask_path格式
                expected_mask_path = str(Path(img_path).parent / (Path(img_path).stem + '_mask.png'))
                if mask_path != expected_mask_path:
                    warnings.append(f"Unexpected mask_path format: {mask_path} (expected: {expected_mask_path})")

    # 3. 打印统计结果
    print("\n=== Validation Results ===\n")

    print(f"Total samples: {total_samples}")
    print(f"Samples with anomaly value: {samples_with_anomaly}/{total_samples}")
    print(f"Samples with mask_path: {samples_with_mask_path}/{total_samples}")
    print(f"Missing mask files: {len(missing_mask_files)}/{total_samples}")
    print(f"Wrong size masks: {len(wrong_size_masks)}/{total_samples}")

    # 4. 详细错误报告
    if errors:
        print(f"\n❌ Found {len(errors)} errors:")
        for i, error in enumerate(errors[:10], 1):
            print(f"   {i}. {error}")
        if len(errors) > 10:
            print(f"   ... and {len(errors) - 10} more errors")

    if warnings:
        print(f"\n⚠️  Found {len(warnings)} warnings:")
        for i, warning in enumerate(warnings[:10], 1):
            print(f"   {i}. {warning}")
        if len(warnings) > 10:
            print(f"   ... and {len(warnings) - 10} more warnings")

    if missing_mask_files:
        print(f"\n📁 Missing mask files (first 10):")
        for path in missing_mask_files[:10]:
            print(f"   - {path}")
        if len(missing_mask_files) > 10:
            print(f"   ... and {len(missing_mask_files) - 10} more")

    if wrong_size_masks:
        print(f"\n📏 Wrong size masks (should be 1604x1604):")
        for item in wrong_size_masks[:10]:
            print(f"   - {item['path']}: {item['size']}")
        if len(wrong_size_masks) > 10:
            print(f"   ... and {len(wrong_size_masks) - 10} more")

    # 5. 最终判断
    print("\n" + "="*50)
    if not errors and not missing_mask_files and not wrong_size_masks:
        print("✅ VALIDATION PASSED!")
        print("All samples have been properly processed.")
        print("Ready for submission!")
        return True
    else:
        print("❌ VALIDATION FAILED!")
        print(f"Please fix {len(errors)} errors, {len(missing_mask_files)} missing files, "
              f"and {len(wrong_size_masks)} wrong-sized masks.")
        return False


def print_statistics(data_root: str, meta_path: str):
    """打印详细统计信息"""
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta_data = json.load(f)

    print("\n=== Detailed Statistics ===\n")
    print(f"{'Class':<25} {'Total':<8} {'OK':<8} {'NG':<8} {'Anomaly':<10} {'Normal':<10} {'Rate%':<10}")
    print("-" * 95)

    total_all = 0
    total_ok = 0
    total_ng = 0
    total_anomaly = 0
    total_normal = 0

    for cls_name, samples in sorted(meta_data['test'].items()):
        count_ok = sum(1 for s in samples if s.get('specie_name') == 'OK')
        count_ng = sum(1 for s in samples if s.get('specie_name') != 'OK')
        count_anomaly = sum(1 for s in samples if s.get('anomaly') in [1, '1'])
        count_normal = sum(1 for s in samples if s.get('anomaly') in [0, '0'])

        total_all += len(samples)
        total_ok += count_ok
        total_ng += count_ng
        total_anomaly += count_anomaly
        total_normal += count_normal

        rate = 100 * count_anomaly / len(samples) if len(samples) > 0 else 0

        print(f"{cls_name:<25} {len(samples):<8} {count_ok:<8} {count_ng:<8} "
              f"{count_anomaly:<10} {count_normal:<10} {rate:.2f}%")

    print("-" * 95)
    rate_all = 100 * total_anomaly / total_all if total_all > 0 else 0
    print(f"{'TOTAL':<25} {total_all:<8} {total_ok:<8} {total_ng:<8} "
          f"{total_anomaly:<10} {total_normal:<10} {rate_all:.2f}%")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Validate test results')
    parser.add_argument('--data_root', type=str, default='/home/xsuper/sxr/ml/data',
                        help='数据根目录')
    parser.add_argument('--meta_path', type=str, default='/home/xsuper/sxr/ml/data/meta.json',
                        help='meta.json路径')
    parser.add_argument('--stats', action='store_true',
                        help='显示详细统计信息')

    args = parser.parse_args()

    # 验证结果
    success = validate_results(args.data_root, args.meta_path)

    # 显示统计
    if args.stats:
        print_statistics(args.data_root, args.meta_path)

    # 返回状态码
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
