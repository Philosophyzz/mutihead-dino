#!/usr/bin/env python3
"""
清理推理生成的mask文件脚本
删除所有推理生成的*_mask.png文件
"""

import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm


def clean_masks(data_root: str, meta_path: str = None, dry_run: bool = False):
    """
    清理所有推理生成的mask文件

    Args:
        data_root: 数据根目录
        meta_path: meta.json路径（可选，如果提供则根据meta_result.json清理）
        dry_run: 如果为True，只显示要删除的文件，不实际删除
    """
    data_root = Path(data_root)

    deleted_files = []

    # 方法1: 如果有meta_result.json，根据其中的mask_path删除
    meta_result_path = data_root / 'meta_result.json'
    if meta_result_path.exists():
        print(f"Found meta_result.json: {meta_result_path}")

        with open(meta_result_path, 'r', encoding='utf-8') as f:
            meta_result = json.load(f)

        # 收集所有mask_path
        mask_paths = []
        for cls_name, samples in meta_result.get('test', {}).items():
            for sample in samples:
                if sample.get('mask_path'):
                    mask_paths.append(sample['mask_path'])

        print(f"Found {len(mask_paths)} mask paths in meta_result.json")

        # 删除mask文件
        for mask_path in tqdm(mask_paths, desc="Deleting masks from meta_result"):
            full_path = data_root / mask_path
            if full_path.exists():
                if not dry_run:
                    full_path.unlink()
                deleted_files.append(str(full_path))

        print(f"✓ Processed masks from meta_result.json (kept meta_result.json)")

    # 方法2: 遍历所有目录，查找*_mask.png文件
    print(f"\nSearching for *_mask.png files in {data_root}...")
    all_mask_files = list(data_root.rglob('*_mask.png'))

    print(f"Found {len(all_mask_files)} *_mask.png files")

    for mask_file in tqdm(all_mask_files, desc="Deleting mask files"):
        if not dry_run:
            try:
                mask_file.unlink()
                if str(mask_file) not in deleted_files:
                    deleted_files.append(str(mask_file))
            except Exception as e:
                print(f"Error deleting {mask_file}: {e}")
        else:
            if str(mask_file) not in deleted_files:
                deleted_files.append(str(mask_file))

    # 统计
    print("\n" + "=" * 60)
    print("Cleanup Summary")
    print("=" * 60)
    print(f"Mask files deleted: {len(deleted_files)}")

    if dry_run:
        print("\n⚠️  DRY RUN MODE - No files were actually deleted")
        print("\nFiles that would be deleted:")
        for f in deleted_files[:20]:  # 只显示前20个
            print(f"  - {f}")
        if len(deleted_files) > 20:
            print(f"  ... and {len(deleted_files) - 20} more")
    else:
        print("\n✓ Cleanup completed successfully!")
        print("✓ meta_result.json was kept (not deleted)")

    return deleted_files


def main():
    parser = argparse.ArgumentParser(
        description='Clean inference-generated mask files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dry run (preview what would be deleted)
  python clean_masks.py --dry-run

  # Actually delete mask files
  python clean_masks.py -y

  # Specify custom data root
  python clean_masks.py --data_root /path/to/data -y

Note: This script only deletes *_mask.png files, not meta_result.json
        """
    )

    parser.add_argument(
        '--data_root',
        type=str,
        default='/home/xsuper/sxr/ml/data',
        help='Data root directory (default: /home/xsuper/sxr/ml/data)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be deleted without actually deleting'
    )
    parser.add_argument(
        '--yes', '-y',
        action='store_true',
        help='Skip confirmation prompt'
    )

    args = parser.parse_args()

    # 确认
    if not args.dry_run and not args.yes:
        print("=" * 60)
        print("WARNING: This will delete all *_mask.png files")
        print(f"Data root: {args.data_root}")
        print("Note: meta_result.json will NOT be deleted")
        print("=" * 60)
        response = input("\nAre you sure you want to continue? [y/N]: ")
        if response.lower() not in ['y', 'yes']:
            print("Cancelled.")
            return

    # 执行清理
    clean_masks(
        data_root=args.data_root,
        dry_run=args.dry_run
    )


if __name__ == '__main__':
    main()
