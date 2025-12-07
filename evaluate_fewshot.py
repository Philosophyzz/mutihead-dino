"""
评估 Few-shot 推理结果
计算图像级和像素级指标：AUROC, F1, Precision, Recall 等
"""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve
)
from collections import defaultdict


def load_ground_truth(data_root, img_path):
    """
    加载真实掩码和标签

    Args:
        data_root: 数据根目录
        img_path: 图像路径

    Returns:
        mask: numpy array (H, W)
        anomaly: 'OK' or 'NG'
    """
    data_root = Path(data_root)

    # 从路径推断标签
    if '/OK/' in img_path:
        anomaly = 'OK'
    elif '/NG/' in img_path:
        anomaly = 'NG'
    else:
        raise ValueError(f"Cannot infer anomaly label from path: {img_path}")

    # 加载掩码
    img_file = data_root / img_path
    mask_file = img_file.parent / f"{img_file.stem}_mask.png"

    if mask_file.exists():
        mask = np.array(Image.open(mask_file).convert('L'))
        mask = (mask > 128).astype(np.float32)
    else:
        # OK 样本可能没有 mask，创建全 0 mask
        img = Image.open(img_file)
        mask = np.zeros((img.size[1], img.size[0]), dtype=np.float32)

    return mask, anomaly


def compute_image_metrics(pred_labels, true_labels, pred_probs):
    """
    计算图像级指标

    Args:
        pred_labels: 预测标签列表 ['OK', 'NG', ...]
        true_labels: 真实标签列表 ['OK', 'NG', ...]
        pred_probs: 预测概率列表 [0.1, 0.9, ...]

    Returns:
        metrics: dict
    """
    # 转换为二值标签
    pred_binary = np.array([1 if p == 'NG' else 0 for p in pred_labels])
    true_binary = np.array([1 if t == 'NG' else 0 for t in true_labels])
    pred_probs = np.array(pred_probs)

    # 计算指标
    auroc = roc_auc_score(true_binary, pred_probs) if len(np.unique(true_binary)) > 1 else 0.0
    f1 = f1_score(true_binary, pred_binary)
    precision = precision_score(true_binary, pred_binary, zero_division=0)
    recall = recall_score(true_binary, pred_binary, zero_division=0)

    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(true_binary, pred_binary).ravel()

    return {
        'auroc': auroc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }


def compute_pixel_metrics(pred_masks, true_masks):
    """
    计算像素级指标

    Args:
        pred_masks: 预测掩码列表 [array, array, ...]
        true_masks: 真实掩码列表 [array, array, ...]

    Returns:
        metrics: dict
    """
    # 展平所有掩码
    pred_flat = np.concatenate([m.flatten() for m in pred_masks])
    true_flat = np.concatenate([m.flatten() for m in true_masks])

    # 计算指标
    if len(np.unique(true_flat)) > 1:
        auroc = roc_auc_score(true_flat, pred_flat)
    else:
        auroc = 0.0

    # 二值化预测
    pred_binary = (pred_flat > 0.5).astype(int)
    true_binary = true_flat.astype(int)

    f1 = f1_score(true_binary, pred_binary, zero_division=0)
    precision = precision_score(true_binary, pred_binary, zero_division=0)
    recall = recall_score(true_binary, pred_binary, zero_division=0)

    # IoU
    intersection = (pred_binary & true_binary).sum()
    union = (pred_binary | true_binary).sum()
    iou = intersection / (union + 1e-6)

    return {
        'auroc': auroc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'iou': iou
    }


def evaluate_results(inference_results, data_root, output_dir):
    """
    评估推理结果

    Args:
        inference_results: 推理结果文件路径或结果列表
        data_root: 数据根目录
        output_dir: 输出目录

    Returns:
        metrics: dict
    """
    # 加载推理结果
    if isinstance(inference_results, (str, Path)):
        with open(inference_results, 'r') as f:
            results = json.load(f)
    else:
        results = inference_results

    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 收集所有预测和真实值
    all_pred_labels = []
    all_true_labels = []
    all_pred_probs = []
    all_pred_masks = []
    all_true_masks = []

    # 按类别统计
    cls_results = defaultdict(lambda: {
        'pred_labels': [],
        'true_labels': [],
        'pred_probs': [],
        'pred_masks': [],
        'true_masks': []
    })

    print("Loading ground truth and predictions...")
    for result in results:
        img_path = result['img_path']
        cls_name = result['cls_name']
        pred_label = result['anomaly_pred']
        pred_prob = result['img_probs']

        # 加载真实标签和掩码
        true_mask, true_label = load_ground_truth(data_root, img_path)

        # 加载预测掩码
        mask_path = output_dir / result['mask_path']
        pred_mask = np.array(Image.open(mask_path).convert('L'))
        pred_mask = (pred_mask / 255.0).astype(np.float32)

        # 调整大小到相同尺寸
        if pred_mask.shape != true_mask.shape:
            pred_mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8))
            pred_mask_img = pred_mask_img.resize((true_mask.shape[1], true_mask.shape[0]), Image.NEAREST)
            pred_mask = np.array(pred_mask_img) / 255.0

        # 收集全局
        all_pred_labels.append(pred_label)
        all_true_labels.append(true_label)
        all_pred_probs.append(pred_prob)
        all_pred_masks.append(pred_mask)
        all_true_masks.append(true_mask)

        # 收集按类别
        cls_results[cls_name]['pred_labels'].append(pred_label)
        cls_results[cls_name]['true_labels'].append(true_label)
        cls_results[cls_name]['pred_probs'].append(pred_prob)
        cls_results[cls_name]['pred_masks'].append(pred_mask)
        cls_results[cls_name]['true_masks'].append(true_mask)

    # 计算全局指标
    print("\nComputing metrics...")
    global_img_metrics = compute_image_metrics(all_pred_labels, all_true_labels, all_pred_probs)
    global_pix_metrics = compute_pixel_metrics(all_pred_masks, all_true_masks)

    print("\n=== Global Metrics ===")
    print("\nImage-level:")
    for key, value in global_img_metrics.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    print("\nPixel-level:")
    for key, value in global_pix_metrics.items():
        print(f"  {key}: {value:.4f}")

    # 计算每个类别的指标
    cls_metrics = {}
    print("\n=== Per-Class Metrics ===")
    for cls_name in sorted(cls_results.keys()):
        cls_data = cls_results[cls_name]

        cls_img_metrics = compute_image_metrics(
            cls_data['pred_labels'],
            cls_data['true_labels'],
            cls_data['pred_probs']
        )

        cls_pix_metrics = compute_pixel_metrics(
            cls_data['pred_masks'],
            cls_data['true_masks']
        )

        cls_metrics[cls_name] = {
            'image': cls_img_metrics,
            'pixel': cls_pix_metrics
        }

        print(f"\n{cls_name}:")
        print(f"  Image AUROC: {cls_img_metrics['auroc']:.4f}, F1: {cls_img_metrics['f1']:.4f}")
        print(f"  Pixel AUROC: {cls_pix_metrics['auroc']:.4f}, F1: {cls_pix_metrics['f1']:.4f}")

    # 保存评估结果
    eval_results = {
        'global': {
            'image': global_img_metrics,
            'pixel': global_pix_metrics
        },
        'per_class': cls_metrics
    }

    eval_file = output_dir / 'evaluation_metrics.json'
    with open(eval_file, 'w') as f:
        json.dump(eval_results, f, indent=2)

    print(f"\nEvaluation results saved to {eval_file}")

    return eval_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, required=True, help='推理结果 JSON 文件')
    parser.add_argument('--data_root', type=str, required=True, help='数据根目录（包含真实标签）')
    parser.add_argument('--output_dir', type=str, required=True, help='推理输出目录（包含预测掩码）')

    args = parser.parse_args()

    evaluate_results(args.results, args.data_root, args.output_dir)


if __name__ == '__main__':
    main()
