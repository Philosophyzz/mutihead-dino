# 快速开始指南

基于 **DINOv2** 的 Few-shot 工业异常检测系统

## 环境准备

### 1. 安装依赖

```bash
cd /home/xsuper/sxr/ml
pip install -r requirements_fewshot.txt
```

需要的主要包：
- `torch >= 2.0.0`
- `torchvision >= 0.15.0`
- `timm >= 0.9.0`（用于加载 DINOv2）
- `scikit-learn`, `numpy`, `pillow`, `tqdm`

### 2. 验证 GPU

```bash
nvidia-smi
# 应该看到 4 个 RTX 5880 GPU
```

## 训练流程

### 步骤 1: 准备训练数据

```bash
python3 prepare_data.py
```

这会：
- 扫描 `data/` 目录下的所有图像
- 排除 `subset_data/meta.json` 中的测试集
- 生成 `train_meta.json`（训练集 + 验证集）

输出示例：
```
总共找到 15000 个样本
测试集包含 2318 个样本
训练集: 11409 个样本
验证集: 1273 个样本
```

### 步骤 2: 启动训练

```bash
./run_training.sh
```

**训练配置（DINOv2 微调）：**
- **模型**: `vit_large_patch14_dinov2.lvd142m`（ViT-L/14, 1024 维）
- **训练策略**: 直接全模型微调（不冻结 backbone）
- **Epochs**: 50
- **Batch size**: 6 per GPU × 4 GPUs = 24
- **学习率**: 5e-5（backbone: 5e-6, heads: 5e-5）
- **Warmup**: 3 epochs
- **图像大小**: 448×448（32×32 patches，每个 patch 14×14）

**训练时间估计：**
- 每个 epoch: ~5-10 分钟（取决于 I/O）
- 总训练时间: ~4-8 小时

**输出：**
- 模型 checkpoints: `outputs/fewshot_training/checkpoints/`
  - `best_model.pth`: 验证集最佳模型
  - `epoch_10.pth`, `epoch_20.pth`, ...: 定期保存
- 训练日志: `train_history.json`

### 步骤 3: 监控训练

训练过程中会显示：
```
Epoch 0/50: 100%|████████| 475/475 [05:23<00:00]
Train Loss: 0.4523, Val Loss: 0.3821
Train: {'loss': 0.4523, 'loss_seg': 0.2341, 'loss_img': 0.1234, 'loss_proto': 0.0948}
Val: {'loss': 0.3821, 'loss_seg': 0.1982, 'loss_img': 0.1123, 'loss_proto': 0.0716}
LR: 0.000017
```

**训练成功的标志：**
- 总损失逐渐下降
- 验证损失低于训练损失或接近
- `loss_proto` 逐渐降低（正常样本靠近原型）

## 推理流程

### 步骤 1: Few-shot 推理

```bash
./run_inference.sh
```

**推理流程：**
1. 加载训练好的模型
2. 为每个类选择 ≤8 个 OK 样本作为支撑集
3. 提取支撑集特征，构建类特定原型
4. 对测试集的每张图像：
   - 提取特征
   - 计算与原型的距离
   - 融合分割头和原型距离
   - 生成 mask 和 anomaly 标签

**输出：**
- 预测掩码: `outputs/fewshot_inference/masks/`
- 推理结果: `inference_results.json`

### 步骤 2: 评估结果

```bash
./run_evaluation.sh
```

**评估指标：**

**图像级指标：**
- AUROC（越高越好）
- F1 Score
- Precision / Recall
- Confusion Matrix（TP, TN, FP, FN）

**像素级指标：**
- AUROC
- F1 Score
- Precision / Recall
- IoU（Intersection over Union）

**输出：**
- `evaluation_metrics.json`: 全局指标 + 每个类别的指标

示例输出：
```
=== Global Metrics ===

Image-level:
  auroc: 0.8934
  f1: 0.8123
  precision: 0.8456
  recall: 0.7812

Pixel-level:
  auroc: 0.8567
  f1: 0.7234
  iou: 0.6789
```

## 文件结构

```
ml/
├── core/                          # 核心模块
│   ├── backbone.py               # DINOv2 Backbone
│   ├── heads.py                  # 分割头、原型头、图像头
│   ├── model.py                  # 完整模型
│   └── dataset.py                # 数据加载器
│
├── prepare_data.py               # 数据准备
├── train_fewshot.py              # 训练脚本（4-GPU DDP）
├── inference_fewshot.py          # Few-shot 推理
├── evaluate_fewshot.py           # 评估脚本
│
├── run_training.sh               # 启动训练
├── run_inference.sh              # 启动推理
├── run_evaluation.sh             # 启动评估
│
├── data/                         # 全部数据
├── subset_data/                  # 测试集
├── train_meta.json               # 训练元数据
└── outputs/                      # 输出
    ├── fewshot_training/
    │   └── checkpoints/
    └── fewshot_inference/
        └── masks/
```

## 关键技术点

### 1. DINOv2 微调策略

**为什么使用 DINOv2？**
- 强大的自监督视觉表征
- 在 few-shot 任务上表现优异
- 无需 CLIP（满足项目约束）

**微调策略：**
- ✅ **直接全模型微调**（不冻结 backbone）
- 使用较小的学习率（5e-5）
- Warmup 3 epochs
- Backbone 学习率 = 0.1 × Heads 学习率

### 2. Few-shot 原型构建

**训练阶段：**
- 维护 10 个全局 Normal prototypes（可学习参数）
- 正常样本的 patch features 靠近原型
- 使用原型损失（proto loss）

**推理阶段：**
- 从支撑集（≤8 个 OK 样本）提取所有 patch features
- 方法 1（mean）: 平均所有 features 作为单一原型
- 方法 2（kmeans）: 聚类生成多个原型

### 3. 分割与原型融合

```
final_score = seg_probs × w + proto_dist × (1-w)
```

- `seg_probs`: 分割头的输出（学习到的 anomaly 模式）
- `proto_dist`: 到原型的距离（基于 few-shot 支撑集）
- `w = 0.5`: 默认权重（可调整）

## 常见问题

### Q1: 显存不足？

**解决方案：**
```bash
# 减小 batch size
BATCH_SIZE=4  # 在 run_training.sh 中修改

# 或减小图像大小
IMG_SIZE=392  # 必须能被 14 整除
```

### Q2: 训练不收敛？

**检查：**
1. 学习率是否太大？尝试 `LR=3e-5`
2. 增加 warmup epochs: `WARMUP_EPOCHS=5`
3. 检查数据标注是否正确

### Q3: 推理结果不理想？

**调优：**
```bash
# 调整融合权重
FUSION_WEIGHT=0.6  # 更依赖分割头
FUSION_WEIGHT=0.4  # 更依赖原型距离

# 增加支撑集大小
MAX_SHOTS=10

# 使用 KMeans 构建多个原型
PROTO_METHOD="kmeans"
```

### Q4: 如何使用单 GPU 训练？

修改 `run_training.sh`：
```bash
export CUDA_VISIBLE_DEVICES=0

python3 train_fewshot.py \
    ... \
    --world_size 1
```

## 下一步

1. **超参数调优**
   - 调整学习率、batch size
   - 调整损失权重
   - 尝试不同的融合权重

2. **模型改进**
   - 多尺度特征融合
   - 加入文本引导（如果允许的话）
   - 数据增强策略

3. **评估分析**
   - 分析每个类别的性能
   - 查看失败案例
   - 可视化 attention maps

## 参考资料

- [DINOv2 论文](https://arxiv.org/abs/2304.07193)
- [Real-IAD 数据集](https://arxiv.org/abs/2403.05419)
- [start.md](start.md) - 详细设计文档
- [README_FEWSHOT.md](README_FEWSHOT.md) - 完整文档
