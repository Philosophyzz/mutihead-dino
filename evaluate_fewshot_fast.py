"""
快速评估 Few-shot 推理结果（优化内存版本）
使用流式处理，避免一次性加载所有像素到内存
"""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from tqdm import tqdm


def load_mask_fast(mask_path, target_size=None):
    """快速加载mask"""
    if mask_path is None or not Path(mask_path).exists():
        return None

    mask = Image.open(mask_path).convert('L')
    if target_size is not None:
        mask = mask.resize(target_size, Image.NEAREST)
    mask = np.array(mask) / 255.0
    return mask


def compute_metrics_fast(pred_binary, true_binary, pred_probs=None):
    """
    快速计算指标

    Args:
        pred_binary: 预测二值标签 (0/1)
        true_binary: 真实二值标签 (0/1)
        pred_probs: 预测概率（可选，用于计算AUROC）

    Returns:
        metrics: dict
    """
    pred_binary = np.asarray(pred_binary)
    true_binary = np.asarray(true_binary)

    # 基础指标
    tp = np.sum((pred_binary == 1) & (true_binary == 1))
    tn = np.sum((pred_binary == 0) & (true_binary == 0))
    fp = np.sum((pred_binary == 1) & (true_binary == 0))
    fn = np.sum((pred_binary == 0) & (true_binary == 1))

    # 计算指标
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(pred_binary)

    metrics = {
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'accuracy': float(accuracy),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }

    # AUROC（如果提供概率）
    if pred_probs is not None and len(np.unique(true_binary)) > 1:
        pred_probs = np.asarray(pred_probs)
        metrics['auroc'] = float(roc_auc_score(true_binary, pred_probs))
    else:
        metrics['auroc'] = 0.0

    return metrics


def compute_pixel_metrics_streaming(results, data_root, output_dir):
    """
    流式计算像素级指标（避免内存溢出）

    使用增量统计，不一次性加载所有像素
    """
    data_root = Path(data_root)
    output_dir = Path(output_dir)

    # NG样本
    ng_results = [r for r in results if '/NG/' in r['img_path']]

    if len(ng_results) == 0:
        return {}, {}

    print(f"NG样本数: {len(ng_results)}")

    # 全局统计（增量计算）
    global_tp = global_tn = global_fp = global_fn = 0

    # 每个类别的统计
    cls_stats = defaultdict(lambda: {'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0})

    # 流式处理
    for result in tqdm(ng_results, desc="像素级"):
        img_path = result['img_path']
        cls_name = result['cls_name']

        # 加载真实mask
        true_mask_path = data_root / img_path.replace('.png', '_mask.png')
        if not true_mask_path.exists():
            # 尝试其他可能的路径
            img_file = data_root / img_path
            true_mask_path = img_file.parent / f"{img_file.stem}_mask.png"

        if not true_mask_path.exists():
            continue

        true_mask = load_mask_fast(true_mask_path)
        if true_mask is None:
            continue

        # 加载预测mask（如果预测为异常）
        mask_rel = result.get('mask_path')
        if mask_rel is not None:
            # 兼容不同保存位置的路径：优先 output_dir，相对 data_root，或绝对路径
            candidates = [
                output_dir / mask_rel,
                data_root / mask_rel,
                Path(mask_rel)
            ]
            pred_mask_path = next((p for p in candidates if p.exists()), None)
            pred_mask = load_mask_fast(pred_mask_path, target_size=(true_mask.shape[1], true_mask.shape[0])) if pred_mask_path else None
        else:
            # 预测为正常，创建全0 mask
            pred_mask = np.zeros_like(true_mask)

        if pred_mask is None:
            continue

        # 二值化
        pred_binary = (pred_mask > 0.5).astype(np.uint8)
        true_binary = (true_mask > 0.5).astype(np.uint8)

        # 增量统计（不保存像素数据）
        tp = np.sum((pred_binary == 1) & (true_binary == 1))
        tn = np.sum((pred_binary == 0) & (true_binary == 0))
        fp = np.sum((pred_binary == 1) & (true_binary == 0))
        fn = np.sum((pred_binary == 0) & (true_binary == 1))

        # 更新全局统计
        global_tp += tp
        global_tn += tn
        global_fp += fp
        global_fn += fn

        # 更新类别统计
        cls_stats[cls_name]['tp'] += tp
        cls_stats[cls_name]['tn'] += tn
        cls_stats[cls_name]['fp'] += fp
        cls_stats[cls_name]['fn'] += fn

    # 计算全局像素级指标
    precision = global_tp / (global_tp + global_fp) if (global_tp + global_fp) > 0 else 0.0
    recall = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = global_tp / (global_tp + global_fp + global_fn) if (global_tp + global_fp + global_fn) > 0 else 0.0

    global_pix_metrics = {
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'iou': float(iou),
        'tp': int(global_tp),
        'tn': int(global_tn),
        'fp': int(global_fp),
        'fn': int(global_fn)
    }

    # 计算每个类别的像素级指标
    cls_pix_metrics = {}
    for cls_name, stats in cls_stats.items():
        tp, tn, fp, fn = stats['tp'], stats['tn'], stats['fp'], stats['fn']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        cls_pix_metrics[cls_name] = {
            'f1': float(f1),
            'precision': float(precision),
            'recall': float(recall),
            'iou': float(iou)
        }

    return global_pix_metrics, cls_pix_metrics


def evaluate_results_fast(inference_results_path, data_root, output_dir):
    """
    快速评估推理结果

    Args:
        inference_results_path: 推理结果 JSON 文件路径
        data_root: 数据根目录（包含真实标签）
        output_dir: 推理输出目录（包含预测掩码）
    """
    print("=" * 60)
    print("快速评估推理结果")
    print("=" * 60)

    # 加载推理结果
    print(f"\n加载推理结果: {inference_results_path}")
    with open(inference_results_path, 'r') as f:
        results = json.load(f)

    data_root = Path(data_root)
    output_dir = Path(output_dir)

    print(f"总样本数: {len(results)}")

    # 收集图像级别的预测和真实标签
    all_pred_labels = []
    all_true_labels = []
    all_pred_probs = []
    cls_data = defaultdict(lambda: {'pred': [], 'true': [], 'probs': []})

    print("\n处理图像级别预测...")
    for result in tqdm(results, desc="图像级"):
        img_path = result['img_path']
        cls_name = result['cls_name']

        # 预测标签和概率
        pred_label = result['anomaly']  # 0 or 1
        pred_prob = result['img_probs']

        # 真实标签：直接使用 specie_name
        specie_name = result.get('specie_name', '')
        true_label = 0 if str(specie_name).upper() == 'OK' else 1

        # 收集数据
        all_pred_labels.append(pred_label)
        all_true_labels.append(true_label)
        all_pred_probs.append(pred_prob)

        cls_data[cls_name]['pred'].append(pred_label)
        cls_data[cls_name]['true'].append(true_label)
        cls_data[cls_name]['probs'].append(pred_prob)

    # 计算图像级别全局指标
    print("\n计算图像级别指标...")
    global_img_metrics = compute_metrics_fast(all_pred_labels, all_true_labels, all_pred_probs)

    print("\n=== 图像级别全局指标 ===")
    print(f"  AUROC:     {global_img_metrics['auroc']:.4f}")
    print(f"  F1:        {global_img_metrics['f1']:.4f}")
    print(f"  Precision: {global_img_metrics['precision']:.4f}")
    print(f"  Recall:    {global_img_metrics['recall']:.4f}")
    print(f"  Accuracy:  {global_img_metrics['accuracy']:.4f}")
    print(f"  TP/TN/FP/FN: {global_img_metrics['tp']}/{global_img_metrics['tn']}/{global_img_metrics['fp']}/{global_img_metrics['fn']}")

    # 计算每个类别的图像级指标
    print("\n=== 各类别图像级指标 ===")
    cls_img_metrics = {}
    for cls_name in sorted(cls_data.keys()):
        cls_metrics = compute_metrics_fast(
            cls_data[cls_name]['pred'],
            cls_data[cls_name]['true'],
            cls_data[cls_name]['probs']
        )
        cls_img_metrics[cls_name] = cls_metrics
        print(f"{cls_name:20s} | AUROC: {cls_metrics['auroc']:.4f}, F1: {cls_metrics['f1']:.4f}")

    # 像素级评估（流式处理，避免内存溢出）
    print("\n处理像素级别预测（仅NG样本）...")
    global_pix_metrics, cls_pix_metrics = compute_pixel_metrics_streaming(results, data_root, output_dir)

    if global_pix_metrics:
        print("\n=== 像素级别全局指标 ===")
        print(f"  F1:        {global_pix_metrics['f1']:.4f}")
        print(f"  Precision: {global_pix_metrics['precision']:.4f}")
        print(f"  Recall:    {global_pix_metrics['recall']:.4f}")
        print(f"  IoU:       {global_pix_metrics['iou']:.4f}")

        print("\n=== 各类别像素级指标 ===")
        for cls_name in sorted(cls_pix_metrics.keys()):
            cls_metrics = cls_pix_metrics[cls_name]
            print(f"{cls_name:20s} | F1: {cls_metrics['f1']:.4f}, IoU: {cls_metrics['iou']:.4f}")
    else:
        print("\n⚠️ 没有像素级数据（没有NG样本或没有mask）")

    # 保存评估结果
    eval_results = {
        'global': {
            'image': global_img_metrics,
            'pixel': global_pix_metrics
        },
        'per_class': {
            cls_name: {
                'image': cls_img_metrics.get(cls_name, {}),
                'pixel': cls_pix_metrics.get(cls_name, {})
            }
            for cls_name in sorted(cls_data.keys())
        }
    }

    eval_file = output_dir / 'evaluation_metrics.json'
    with open(eval_file, 'w') as f:
        json.dump(eval_results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"✅ 评估完成！结果保存到: {eval_file}")
    print("=" * 60)

    return eval_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, required=True, help='推理结果 JSON 文件')
    parser.add_argument('--data_root', type=str, required=True, help='数据根目录（包含真实标签）')
    parser.add_argument('--output_dir', type=str, required=True, help='推理输出目录（包含预测掩码）')

    args = parser.parse_args()

    evaluate_results_fast(args.results, args.data_root, args.output_dir)


if __name__ == '__main__':
    main()
