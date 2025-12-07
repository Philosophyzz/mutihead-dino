"""
验证像素级评估逻辑
检查是否有样本被遗漏或计算错误
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm


def load_mask(mask_path):
    """加载并二值化mask"""
    if not Path(mask_path).exists():
        return None
    mask = np.array(Image.open(mask_path).convert('L'))
    return (mask > 128).astype(np.uint8)


def main():
    # 加载推理结果
    with open('./outputs/fewshot_inference/inference_results.json', 'r') as f:
        results = json.load(f)

    data_root = Path('./data')
    output_dir = Path('./outputs/fewshot_inference')

    # 统计信息
    total_ng = 0
    ng_pred_ng = 0  # 真实NG，预测NG
    ng_pred_ok = 0  # 真实NG，预测OK (FN)

    mask_not_found = 0
    pred_mask_not_found = 0

    # 像素级统计
    total_tp = total_tn = total_fp = total_fn = 0

    # 每个类别的详细信息
    cls_details = {}

    print("=" * 60)
    print("验证像素级评估")
    print("=" * 60)

    # 筛选真实NG样本
    ng_results = [r for r in results if '/NG/' in r['img_path']]
    total_ng = len(ng_results)

    print(f"\n真实NG样本总数: {total_ng}")

    for result in tqdm(ng_results, desc="检查NG样本"):
        img_path = result['img_path']
        cls_name = result['cls_name']
        pred_anomaly = result['anomaly']  # 0 or 1

        # 初始化类别统计
        if cls_name not in cls_details:
            cls_details[cls_name] = {
                'total': 0,
                'pred_ng': 0,
                'pred_ok': 0,
                'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
                'mask_not_found': 0,
                'pred_mask_not_found': 0
            }

        cls_details[cls_name]['total'] += 1

        # 加载真实mask
        true_mask_path = data_root / img_path.replace('.png', '_mask.png')
        if not true_mask_path.exists():
            img_file = data_root / img_path
            true_mask_path = img_file.parent / f"{img_file.stem}_mask.png"

        if not true_mask_path.exists():
            mask_not_found += 1
            cls_details[cls_name]['mask_not_found'] += 1
            continue

        true_mask = load_mask(true_mask_path)
        if true_mask is None:
            mask_not_found += 1
            cls_details[cls_name]['mask_not_found'] += 1
            continue

        # 加载预测mask
        if pred_anomaly == 1:
            # 预测为异常
            ng_pred_ng += 1
            cls_details[cls_name]['pred_ng'] += 1

            mask_rel = result.get('mask_path')
            if mask_rel is not None:
                # 尝试多个可能的路径
                candidates = [
                    output_dir / mask_rel,
                    data_root / mask_rel,
                    Path(mask_rel)
                ]
                pred_mask_path = next((p for p in candidates if p.exists()), None)

                if pred_mask_path:
                    pred_mask = load_mask(pred_mask_path)
                    if pred_mask is not None:
                        # 调整大小
                        if pred_mask.shape != true_mask.shape:
                            pred_mask = np.array(Image.fromarray((pred_mask * 255).astype(np.uint8)).resize(
                                (true_mask.shape[1], true_mask.shape[0]), Image.NEAREST
                            )) // 255
                    else:
                        pred_mask_not_found += 1
                        cls_details[cls_name]['pred_mask_not_found'] += 1
                        continue
                else:
                    pred_mask_not_found += 1
                    cls_details[cls_name]['pred_mask_not_found'] += 1
                    continue
            else:
                # mask_path为null，但预测为异常？这不应该发生
                print(f"⚠️ 警告: 预测为异常但 mask_path=null: {img_path}")
                pred_mask = np.zeros_like(true_mask)
        else:
            # 预测为正常（FN情况）
            ng_pred_ok += 1
            cls_details[cls_name]['pred_ok'] += 1
            pred_mask = np.zeros_like(true_mask)

        # 计算像素级混淆矩阵
        tp = np.sum((pred_mask == 1) & (true_mask == 1))
        tn = np.sum((pred_mask == 0) & (true_mask == 0))
        fp = np.sum((pred_mask == 1) & (true_mask == 0))
        fn = np.sum((pred_mask == 0) & (true_mask == 1))

        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

        cls_details[cls_name]['tp'] += tp
        cls_details[cls_name]['tn'] += tn
        cls_details[cls_name]['fp'] += fp
        cls_details[cls_name]['fn'] += fn

    # 输出统计
    print("\n" + "=" * 60)
    print("图像级统计:")
    print(f"  真实NG样本: {total_ng}")
    print(f"  预测为NG: {ng_pred_ng}")
    print(f"  预测为OK (FN): {ng_pred_ok}")
    print(f"  真实mask未找到: {mask_not_found}")
    print(f"  预测mask未找到: {pred_mask_not_found}")

    print("\n" + "=" * 60)
    print("像素级统计 (所有NG样本):")
    print(f"  TP: {total_tp:,}")
    print(f"  TN: {total_tn:,}")
    print(f"  FP: {total_fp:,}")
    print(f"  FN: {total_fn:,}")

    # 计算指标
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0

    print(f"\n  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  IoU:       {iou:.4f}")

    # 每个类别的详细信息
    print("\n" + "=" * 60)
    print("各类别详细统计:")
    print("=" * 60)

    for cls_name in sorted(cls_details.keys()):
        details = cls_details[cls_name]
        print(f"\n{cls_name}:")
        print(f"  总NG样本: {details['total']}")
        print(f"  预测为NG: {details['pred_ng']}")
        print(f"  预测为OK: {details['pred_ok']}")

        if details['mask_not_found'] > 0:
            print(f"  ⚠️ 真实mask未找到: {details['mask_not_found']}")
        if details['pred_mask_not_found'] > 0:
            print(f"  ⚠️ 预测mask未找到: {details['pred_mask_not_found']}")

        # 像素级指标
        tp, tn, fp, fn = details['tp'], details['tn'], details['fp'], details['fn']
        if tp + tn + fp + fn > 0:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

            print(f"  像素 - TP: {tp:,}, TN: {tn:,}, FP: {fp:,}, FN: {fn:,}")
            print(f"  像素 - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, IoU: {iou:.4f}")

    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
