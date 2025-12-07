#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动准确率评估脚本
评估meta_result.json中的anomaly预测是否与specie_name一致
规则: anomaly=0 对应 specie_name='OK'
      anomaly=1 对应 specie_name!='OK' (所有缺陷类型)
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple


class AccuracyEvaluator:
    """准确率评估器"""

    def __init__(self, meta_result_path: str):
        """
        Args:
            meta_result_path: meta_result.json文件路径
        """
        self.meta_result_path = Path(meta_result_path)

        if not self.meta_result_path.exists():
            raise FileNotFoundError(f"Meta result file not found: {meta_result_path}")

        # 加载结果数据
        with open(self.meta_result_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        # 统计结果
        self.total_samples = 0
        self.correct_predictions = 0
        self.wrong_predictions = 0

        # 按类别统计
        self.class_stats = defaultdict(lambda: {
            'total': 0,
            'correct': 0,
            'wrong': 0,
            'tp': 0,  # True Positive (正确预测为异常)
            'tn': 0,  # True Negative (正确预测为正常)
            'fp': 0,  # False Positive (错误预测为异常)
            'fn': 0   # False Negative (错误预测为正常)
        })

        # 错误样本记录
        self.errors = []

    def evaluate(self) -> Dict:
        """执行评估"""
        print(f"\n{'='*70}")
        print(f"  Evaluating Predictions from: {self.meta_result_path.name}")
        print(f"{'='*70}\n")

        # 遍历所有test类别的样本
        for class_name, samples in self.data.get('test', {}).items():
            for sample in samples:
                self._evaluate_sample(sample, class_name)

        # 计算统计指标
        results = self._calculate_metrics()

        return results

    def _evaluate_sample(self, sample: Dict, class_name: str):
        """评估单个样本"""
        self.total_samples += 1

        # 获取预测和真实标签
        predicted_anomaly = sample.get('anomaly', -1)
        specie_name = sample.get('specie_name', '')
        img_path = sample.get('img_path', '')

        # 真实标签: OK=0 (正常), 其他=1 (异常)
        true_anomaly = 0 if specie_name == 'OK' else 1

        # 判断预测是否正确
        is_correct = (predicted_anomaly == true_anomaly)

        # 更新全局统计
        if is_correct:
            self.correct_predictions += 1
        else:
            self.wrong_predictions += 1
            self.errors.append({
                'img_path': img_path,
                'class_name': class_name,
                'specie_name': specie_name,
                'true_anomaly': true_anomaly,
                'predicted_anomaly': predicted_anomaly
            })

        # 更新类别统计
        stats = self.class_stats[class_name]
        stats['total'] += 1

        if is_correct:
            stats['correct'] += 1
            if true_anomaly == 1:
                stats['tp'] += 1  # 正确预测为异常
            else:
                stats['tn'] += 1  # 正确预测为正常
        else:
            stats['wrong'] += 1
            if predicted_anomaly == 1:
                stats['fp'] += 1  # 错误预测为异常 (假阳性)
            else:
                stats['fn'] += 1  # 错误预测为正常 (假阴性)

    def _calculate_metrics(self) -> Dict:
        """计算评估指标"""
        results = {
            'overall': {},
            'per_class': {},
            'confusion_matrix': {
                'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0
            }
        }

        # 全局指标
        accuracy = self.correct_predictions / self.total_samples if self.total_samples > 0 else 0
        error_rate = self.wrong_predictions / self.total_samples if self.total_samples > 0 else 0

        results['overall'] = {
            'total_samples': self.total_samples,
            'correct': self.correct_predictions,
            'wrong': self.wrong_predictions,
            'accuracy': accuracy,
            'error_rate': error_rate
        }

        # 计算混淆矩阵的全局指标
        total_tp = sum(stats['tp'] for stats in self.class_stats.values())
        total_tn = sum(stats['tn'] for stats in self.class_stats.values())
        total_fp = sum(stats['fp'] for stats in self.class_stats.values())
        total_fn = sum(stats['fn'] for stats in self.class_stats.values())

        results['confusion_matrix'] = {
            'tp': total_tp,
            'tn': total_tn,
            'fp': total_fp,
            'fn': total_fn
        }

        # 计算精确率、召回率、F1分数
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results['overall']['precision'] = precision
        results['overall']['recall'] = recall
        results['overall']['f1_score'] = f1_score

        # 每个类别的指标
        for class_name, stats in sorted(self.class_stats.items()):
            class_accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0

            # 类别级别的精确率和召回率
            class_precision = stats['tp'] / (stats['tp'] + stats['fp']) if (stats['tp'] + stats['fp']) > 0 else 0
            class_recall = stats['tp'] / (stats['tp'] + stats['fn']) if (stats['tp'] + stats['fn']) > 0 else 0
            class_f1 = 2 * (class_precision * class_recall) / (class_precision + class_recall) if (class_precision + class_recall) > 0 else 0

            results['per_class'][class_name] = {
                'total': stats['total'],
                'correct': stats['correct'],
                'wrong': stats['wrong'],
                'accuracy': class_accuracy,
                'tp': stats['tp'],
                'tn': stats['tn'],
                'fp': stats['fp'],
                'fn': stats['fn'],
                'precision': class_precision,
                'recall': class_recall,
                'f1_score': class_f1
            }

        return results

    def print_results(self, results: Dict, show_errors: bool = False, max_errors: int = 10):
        """打印评估结果"""
        overall = results['overall']
        cm = results['confusion_matrix']

        # 打印全局结果
        print(f"{'='*70}")
        print(f"  Overall Results")
        print(f"{'='*70}")
        print(f"  Total Samples:     {overall['total_samples']}")
        print(f"  Correct:           {overall['correct']} ({overall['accuracy']*100:.2f}%)")
        print(f"  Wrong:             {overall['wrong']} ({overall['error_rate']*100:.2f}%)")
        print(f"  Accuracy:          {overall['accuracy']*100:.2f}%")
        print(f"\n  Precision:         {overall['precision']*100:.2f}%")
        print(f"  Recall:            {overall['recall']*100:.2f}%")
        print(f"  F1 Score:          {overall['f1_score']*100:.2f}%")
        print()

        # 打印混淆矩阵
        print(f"{'='*70}")
        print(f"  Confusion Matrix")
        print(f"{'='*70}")
        print(f"                    Predicted Normal (0)  |  Predicted Anomaly (1)")
        print(f"  {'-'*66}")
        print(f"  True Normal (OK)    TN: {cm['tn']:6d}            |  FP: {cm['fp']:6d}")
        print(f"  True Anomaly        FN: {cm['fn']:6d}            |  TP: {cm['tp']:6d}")
        print()

        # 打印每个类别的结果
        print(f"{'='*70}")
        print(f"  Per-Class Results")
        print(f"{'='*70}")
        print(f"  {'Class':<15} {'Total':>7} {'Correct':>8} {'Wrong':>7} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}")
        print(f"  {'-'*68}")

        for class_name, stats in sorted(results['per_class'].items()):
            print(f"  {class_name:<15} {stats['total']:7d} {stats['correct']:8d} {stats['wrong']:7d} "
                  f"{stats['accuracy']*100:7.2f}% {stats['precision']*100:7.2f}% "
                  f"{stats['recall']*100:7.2f}% {stats['f1_score']*100:7.2f}%")

        print()

        # 打印错误样本
        if show_errors and self.errors:
            print(f"{'='*70}")
            print(f"  Error Samples (showing first {max_errors})")
            print(f"{'='*70}")

            for i, error in enumerate(self.errors[:max_errors], 1):
                print(f"\n  Error #{i}:")
                print(f"    Path:       {error['img_path']}")
                print(f"    Class:      {error['class_name']}")
                print(f"    Species:    {error['specie_name']}")
                print(f"    True:       {error['true_anomaly']} ({'Normal' if error['true_anomaly']==0 else 'Anomaly'})")
                print(f"    Predicted:  {error['predicted_anomaly']} ({'Normal' if error['predicted_anomaly']==0 else 'Anomaly'})")

            if len(self.errors) > max_errors:
                print(f"\n  ... and {len(self.errors) - max_errors} more errors")

            print()

    def save_results(self, output_path: str, results: Dict):
        """保存评估结果到JSON文件"""
        output_path = Path(output_path)

        # 准备保存数据
        save_data = {
            'meta_result_file': str(self.meta_result_path),
            'evaluation_results': results,
            'error_samples': self.errors
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        print(f"✓ Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='评估anomaly预测准确率',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本评估
  python evaluate_accuracy.py --meta_result data/meta_result.json

  # 显示错误样本
  python evaluate_accuracy.py --meta_result data/meta_result.json --show_errors

  # 保存评估结果
  python evaluate_accuracy.py --meta_result data/meta_result.json --output evaluation_results.json

  # 显示更多错误样本
  python evaluate_accuracy.py --meta_result data/meta_result.json --show_errors --max_errors 20
        """
    )

    parser.add_argument(
        '--meta_result',
        type=str,
        default='data/meta_result.json',
        help='meta_result.json文件路径 (默认: data/meta_result.json)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='保存评估结果的JSON文件路径 (可选)'
    )

    parser.add_argument(
        '--show_errors',
        action='store_true',
        help='显示错误预测的样本'
    )

    parser.add_argument(
        '--max_errors',
        type=int,
        default=10,
        help='最多显示多少个错误样本 (默认: 10)'
    )

    args = parser.parse_args()

    try:
        # 创建评估器
        evaluator = AccuracyEvaluator(args.meta_result)

        # 执行评估
        results = evaluator.evaluate()

        # 打印结果
        evaluator.print_results(results, show_errors=args.show_errors, max_errors=args.max_errors)

        # 保存结果
        if args.output:
            evaluator.save_results(args.output, results)

        print(f"{'='*70}")
        print(f"  Evaluation completed successfully!")
        print(f"{'='*70}\n")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
