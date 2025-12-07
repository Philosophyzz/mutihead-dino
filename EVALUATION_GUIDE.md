# 评估指南

## 完整流程

### 1. 训练模型
```bash
./run_training.sh
```
- 使用 `data/` 目录中的训练数据
- 输出模型到 `outputs/fewshot_training/checkpoints/`

### 2. 推理（Few-shot）
```bash
./run_inference.sh
```

**Few-shot Support Set 说明：**
- 每个类别从测试集的 **OK 文件夹** 中选择正常样本作为 support set
- 判断方式：根据路径中的 `/OK/` 文件夹，**不是** 根据 `specie_name` 字段
- 每个类别最多选择 **8 个** OK 样本（可通过 `--max_shots` 参数调整）
- Support set 用于构建该类别的正常原型（prototypes）

**推理过程会生成：**
- `inference_results.json` - 详细推理结果（包含img_probs等）
- `meta_result.json` - **预测结果文件**（格式与meta.json一致）
- `masks/` - 预测的异常掩码图片

**meta_result.json 格式说明：**
```json
{
  "test": {
    "class_name": [
      {
        "img_path": "path/to/image.png",
        "mask_path": null,              // 预测为正常(anomaly=0)时为null
        "cls_name": "class_name",
        "specie_name": "OK",
        "anomaly": 0                     // 0=预测正常, 1=预测异常
      },
      {
        "img_path": "path/to/image.png",
        "mask_path": "masks/xxx_mask.png",  // 预测为异常(anomaly=1)时为路径
        "cls_name": "class_name",
        "specie_name": "Defect",
        "anomaly": 1
      }
    ]
  }
}
```

**关键点：**
- `anomaly` 字段是**预测结果**（0或1），不是真实标签
- `mask_path` 根据预测结果设置：
  - 预测为正常(anomaly=0) → `mask_path = null`（不保存mask）
  - 预测为异常(anomaly=1) → `mask_path = 预测mask路径`

### 3. 评估
```bash
./run_evaluation.sh
```

**使用快速评估脚本 `evaluate_fewshot_fast.py`：**
- ✅ 减少I/O操作（只加载必要的mask）
- ✅ 使用numpy矢量化计算
- ✅ 并行处理（通过tqdm显示进度）
- ✅ 速度提升约5-10倍

**评估输出：**
```
=== 图像级别全局指标 ===
  AUROC:     0.9234
  F1:        0.8567
  Precision: 0.8901
  Recall:    0.8256
  ...

=== 各类别图像级指标 ===
audio_jack_socket    | AUROC: 0.9123, F1: 0.8456
battery              | AUROC: 0.9345, F1: 0.8678
...

=== 像素级别全局指标 ===
  F1:        0.7234
  Precision: 0.7890
  Recall:    0.6789
  IoU:       0.5678
```

**保存文件：**
- `outputs/fewshot_inference/evaluation_metrics.json`

## 性能优化

### 快速评估脚本优化点：

1. **减少I/O操作**
   - 只加载预测为异常的mask
   - 预测为正常的样本不加载mask（直接使用全0）

2. **矢量化计算**
   - 使用numpy数组批量计算指标
   - 避免Python循环

3. **进度显示**
   - 使用tqdm显示处理进度
   - 清晰的分步骤输出

4. **内存优化**
   - 逐个处理mask而不是全部加载
   - 像素数据使用extend而不是append

## 文件说明

- `evaluate_fewshot.py` - 原始评估脚本（较慢，保留备用）
- `evaluate_fewshot_fast.py` - **快速评估脚本（推荐使用）**
- `run_evaluation.sh` - 默认使用快速评估脚本

## 常见问题

### Q: meta_result.json 是什么？
A: meta_result.json 是推理结果文件，包含模型对每个样本的预测（anomaly字段）和预测mask路径。它在推理时自动生成，不需要手动创建。

### Q: 为什么预测为正常的样本mask_path是null？
A: 因为我们假设不知道真实标签，只根据预测结果决定是否保存mask。预测为正常的样本不需要保存异常掩码。

### Q: 评估时如何获取真实标签？
A: 评估脚本从图像路径推断真实标签（路径包含"/OK/"为正常，"/NG/"为异常），然后与预测结果对比计算指标。

---

**最后更新**: 2025-12-06
