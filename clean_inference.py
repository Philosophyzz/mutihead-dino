#!/usr/bin/env python3
"""
清除推理输出文件
自动检测并删除推理结果：
- JSON文件 (inference_results.json, meta_result.json, evaluation_metrics.json)
- masks/ 目录
- 所有 _mask.png 和 _predmask.png 文件（递归搜索）
"""

import argparse
import shutil
from pathlib import Path


def find_inference_outputs(base_dir='.'):
    """
    自动检测所有包含推理输出的目录

    Returns:
        list of Path: 包含推理输出的目录列表
    """
    base_dir = Path(base_dir)
    output_dirs = []

    # 可能的输出目录
    candidates = [
        base_dir / 'outputs' / 'fewshot_inference',
        base_dir / 'subset_data',
        base_dir / 'data',
        base_dir,  # 当前目录
    ]

    for candidate in candidates:
        if not candidate.exists():
            continue

        # 检查是否包含推理输出文件
        has_output = False

        # JSON文件
        for file_name in ['inference_results.json', 'meta_result.json']:
            if (candidate / file_name).exists():
                has_output = True
                break

        # masks目录
        if (candidate / 'masks').exists() and (candidate / 'masks').is_dir():
            has_output = True

        # 对于 subset_data 和 data 目录，检查是否有 _mask.png 或 _predmask.png 文件
        if candidate.name in ['subset_data', 'data']:
            if list(candidate.rglob('*_mask.png')) or list(candidate.rglob('*_predmask.png')):
                has_output = True

        if has_output and candidate not in output_dirs:
            output_dirs.append(candidate)

    return output_dirs


def clean_inference(output_dir, force=False, dry_run=False):
    """
    清除推理输出文件

    Args:
        output_dir: 推理输出目录
        force: 是否强制删除（不询问）
        dry_run: 只显示会删除什么，不实际删除

    Returns:
        int: 删除的项目数
    """
    output_dir = Path(output_dir)

    if not output_dir.exists():
        return 0

    # 检查需要删除的文件
    files_to_delete = []
    dirs_to_delete = []

    # JSON文件
    json_files_to_check = ['inference_results.json', 'meta_result.json', 'evaluation_metrics.json']
    for json_file in json_files_to_check:
        json_path = output_dir / json_file
        if json_path.exists():
            files_to_delete.append(json_path)

    # masks目录
    masks_dir = output_dir / 'masks'
    if masks_dir.exists() and masks_dir.is_dir():
        mask_count = len(list(masks_dir.glob('*.png')))
        dirs_to_delete.append((masks_dir, mask_count))

    # 递归搜索所有预测mask文件（_mask.png 和 _predmask.png）
    # 只在 subset_data 目录中搜索
    subset_data_dir = output_dir.parent / 'subset_data'
    if subset_data_dir.exists():
        # 搜索 _mask.png（新格式）
        mask_files = list(subset_data_dir.rglob('*_mask.png'))
        files_to_delete.extend(mask_files)

        # 搜索 _predmask.png（旧格式）
        predmask_files = list(subset_data_dir.rglob('*_predmask.png'))
        files_to_delete.extend(predmask_files)

    # 去重
    files_to_delete = list(set(files_to_delete))

    # 如果没有文件需要删除
    if not files_to_delete and not dirs_to_delete:
        return 0

    # 显示将要删除的内容
    print(f"\n📁 {output_dir}")

    # 显示JSON文件
    json_files = [f for f in files_to_delete if f.suffix == '.json']
    for file_path in json_files:
        size = file_path.stat().st_size
        size_mb = size / (1024 * 1024)
        if size_mb < 0.1:
            print(f"   - {file_path.name} ({size:,} bytes)")
        else:
            print(f"   - {file_path.name} ({size_mb:.2f} MB)")

    # 显示预测mask文件
    mask_files = [f for f in files_to_delete if f.suffix == '.png']
    if mask_files:
        total_size = sum(f.stat().st_size for f in mask_files)
        size_mb = total_size / (1024 * 1024)
        print(f"   - {len(mask_files):,} 个预测mask文件 ({size_mb:.2f} MB)")

    # 显示masks目录
    for dir_path, count in dirs_to_delete:
        print(f"   - {dir_path.name}/ 目录 ({count:,} 个文件)")

    # Dry run 模式
    if dry_run:
        return len(files_to_delete) + len(dirs_to_delete)

    # 确认删除
    if not force:
        response = input(f"\n删除 {output_dir} 中的文件? [y/N] ").strip().lower()
        if response not in ['y', 'yes']:
            print("   跳过。")
            return 0

    # 执行删除
    deleted_count = 0

    # 删除JSON文件
    for file_path in json_files:
        try:
            file_path.unlink()
            print(f"   ✓ 已删除 {file_path.name}")
            deleted_count += 1
        except Exception as e:
            print(f"   ✗ 删除失败 {file_path.name}: {e}")

    # 删除预测mask文件
    mask_deleted = 0
    for file_path in mask_files:
        try:
            file_path.unlink()
            mask_deleted += 1
            deleted_count += 1
        except Exception as e:
            print(f"   ✗ 删除失败 {file_path.name}: {e}")

    if mask_deleted > 0:
        print(f"   ✓ 已删除 {mask_deleted:,} 个预测mask文件")

    # 删除masks目录
    for dir_path, _ in dirs_to_delete:
        try:
            shutil.rmtree(dir_path)
            print(f"   ✓ 已删除 {dir_path.name}/ 目录")
            deleted_count += 1
        except Exception as e:
            print(f"   ✗ 删除失败 {dir_path.name}/: {e}")

    return deleted_count


def main():
    parser = argparse.ArgumentParser(
        description='清除推理输出文件（JSON、masks目录、预测mask）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  %(prog)s                    # 自动检测并交互式删除
  %(prog)s -f                 # 自动检测并强制删除
  %(prog)s --dry-run          # 预览模式，只显示不删除
  %(prog)s --output_dir data  # 只清理指定目录

说明:
  脚本会递归搜索并删除所有 _mask.png 和 _predmask.png 文件。
  这些文件都是推理生成的预测mask，可以安全删除。
        '''
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        help='推理输出目录（默认：自动检测所有可能的位置）'
    )
    parser.add_argument(
        '-f', '--force',
        action='store_true',
        help='强制删除，不询问确认'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='只显示会删除什么，不实际删除'
    )

    args = parser.parse_args()

    print("=" * 60)
    if args.dry_run:
        print("清除推理输出文件（预览模式）")
    else:
        print("清除推理输出文件")
    print("=" * 60)

    # 如果指定了输出目录，只清理该目录
    if args.output_dir:
        output_dirs = [Path(args.output_dir)]
    else:
        # 自动检测所有可能的输出目录
        print("\n🔍 自动检测推理输出目录...")
        output_dirs = find_inference_outputs()

        if not output_dirs:
            print("\n未找到推理输出文件。")
            return

        print(f"找到 {len(output_dirs)} 个包含推理输出的目录：")
        for d in output_dirs:
            print(f"  - {d}")

    # 清理每个目录
    total_deleted = 0
    for output_dir in output_dirs:
        deleted = clean_inference(output_dir, args.force, args.dry_run)
        total_deleted += deleted

    # 总结
    print("\n" + "=" * 60)
    if args.dry_run:
        print(f"预览完成！共 {total_deleted} 项可删除。")
    else:
        print(f"✅ 清理完成！删除了 {total_deleted} 项。")
    print("=" * 60)


if __name__ == '__main__':
    main()
