# Few-shot 工业异常检测模型

基于 DINOv2 的 Few-shot 工业异常检测系统，支持图像级异常检测和像素级缺陷分割。

## 项目结构

```
ml/
├── core/                          # 核心模块
│   ├── backbone.py               # DINOv3 Backbone
│   ├── heads.py                  # 分割头、原型头、图像级分类头
│   ├── model.py                  # 完整模型和损失函数
│   └── dataset.py                # 数据集加载器
│
├── prepare_data.py               # 数据准备：生成训练元数据
├── train_fewshot.py              # 训练脚本（支持 4-GPU DDP）
├── inference_fewshot.py          # Few-shot 推理脚本
├── evaluate_fewshot.py           # 评估脚本
│
├── run_training.sh               # 启动训练
├── run_inference.sh              # 启动推理
├── run_evaluation.sh             # 启动评估
│
├── data/                         # 全部数据（Real-IAD）
├── subset_data/                  # 测试集数据
├── train_meta.json               # 训练集元数据（自动生成）
└── outputs/                      # 输出目录
```

## 模型架构

### 核心组件

1. **DinoBackbone**: DINOv3 ViT-L/16 预训练模型
   - 输出 patch tokens (B, N, C) 和 CLS token (B, C)
   - 特征维度: 1024
   - Patch 大小: 16×16

2. **SegHead**: 像素级分割头
   - 从 patch tokens 生成 anomaly mask
   - 输出: (B, 1, H, W)

3. **ProtoHead**: 原型度量模块
   - 训练阶段: 维护全局 Normal prototypes
   - 推理阶段: 使用 few-shot OK 样本构建类特定 prototypes
   - 输出: 原型距离图 (B, 1, H, W)

4. **ImageHead**: 图像级异常分类
   - 基于 CLS token
   - 输出: anomaly 概率 (B, 1)

### 损失函数

```
L = λ_seg * L_seg + λ_img * L_img + λ_proto * L_proto
```

- **L_seg**: 分割损失 (BCE + Dice)
- **L_img**: 图像级分类损失 (BCE)
- **L_proto**: 原型度量损失（正常样本靠近原型）

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements_fewshot.txt
```

### 2. 准备数据

```bash
python3 prepare_data.py
```

这将扫描 `data/` 目录，排除测试集，生成 `train_meta.json`。

### 3. 训练模型

```bash
chmod +x run_training.sh
./run_training.sh
```

训练参数：
- **epochs**: 50
- **batch_size**: 6 per GPU (总 batch_size = 24)
- **img_size**: 448×448
- **lr**: 1e-4 (backbone: 1e-5)
- **warmup**: 5 epochs
- **unfreeze_epoch**: 10 (第 10 个 epoch 后解冻 backbone)

输出：
- 模型 checkpoints: `outputs/fewshot_training/checkpoints/`
- 最佳模型: `best_model.pth`
- 训练历史: `train_history.json`

### 4. Few-shot 推理

```bash
chmod +x run_inference.sh
./run_inference.sh
```

推理流程：
1. 从测试集中为每个类选择 ≤8 个 OK 样本作为支撑集
2. 提取支撑集特征，构建类特定原型
3. 对测试样本进行推理：
   - 提取特征
   - 计算与原型的距离
   - 融合分割头和原型距离
   - 生成最终的 mask 和 anomaly 标签

输出：
- 预测掩码: `outputs/fewshot_inference/masks/`
- 推理结果: `inference_results.json`

### 5. 评估结果

```bash
chmod +x run_evaluation.sh
./run_evaluation.sh
```

评估指标：
- **图像级**: AUROC, F1, Precision, Recall, Accuracy
- **像素级**: AUROC, F1, Precision, Recall, IoU

输出：
- 评估结果: `outputs/fewshot_inference/evaluation_metrics.json`
- 全局指标 + 每个类别的指标

## 高级配置

### 训练阶段

修改 `run_training.sh` 中的参数：

```bash
# 调整 batch size（根据显存）
BATCH_SIZE=8

# 调整图像大小
IMG_SIZE=392  # 必须能被 16 整除

# 调整原型数量
NUM_PROTOTYPES=15

# 调整损失权重
LAMBDA_SEG=1.0
LAMBDA_IMG=1.0
LAMBDA_PROTO=0.5
```

### 推理阶段

修改 `run_inference.sh` 中的参数：

```bash
# 调整支撑集大小
MAX_SHOTS=5

# 选择原型构建方法
PROTO_METHOD="kmeans"  # or "mean"

# 调整融合权重
FUSION_WEIGHT=0.6  # 0.5 表示分割头和原型距离各占 50%
```

## 性能优化建议

### 训练优化

1. **冻结 backbone**（前 10 epoch）
   - 先训练分割头和原型头
   - 后解冻 backbone 进行微调

2. **混合精度训练**
   - 自动使用 `torch.cuda.amp`
   - 减少显存占用，提速训练

3. **学习率策略**
   - Warmup 5 epochs
   - Cosine decay
   - Backbone 学习率 = 0.1 × Head 学习率

### 推理优化

1. **原型构建方法**
   - `mean`: 快速，单个原型
   - `kmeans`: 多个原型，更精确但较慢

2. **融合权重调整**
   - 增大 `fusion_weight`: 更依赖分割头
   - 减小 `fusion_weight`: 更依赖原型距离

## 数据统计

### 训练集

- 总样本: 11,409
- OK: 2,159 / NG: 9,250
- 12 个类别（每类 ~950 样本）

### 验证集

- 总样本: 1,273
- OK: 240 / NG: 1,033
- 每类 ~106 样本

### 测试集

- 总样本: 2,318
- 12 个类别
- 每类提供 ≤8 个 OK 样本作为 few-shot 支撑集

## 预期性能

基于 DINOv3 的 few-shot 异常检测在类似任务上的性能：

- **图像级 AUROC**: 85-95%
- **像素级 AUROC**: 80-90%
- **图像级 F1**: 75-85%
- **像素级 F1**: 60-75%

实际性能取决于：
- 训练数据质量
- 超参数调优
- Few-shot 支撑集质量

## 常见问题

### 1. 显存不足

- 减小 `batch_size`
- 减小 `img_size`
- 减小 `hidden_dim`

### 2. 训练不收敛

- 增加 `warmup_epochs`
- 降低 `lr`
- 检查数据质量（是否有错误标注）

### 3. 推理速度慢

- 减小 `max_shots`
- 使用 `proto_method="mean"` 而非 `kmeans`
- 批量推理（增大 `batch_size`）

## 参考文献

1. DINOv3: [https://arxiv.org/abs/2304.07193](https://arxiv.org/abs/2304.07193)
2. Real-IAD: [https://arxiv.org/abs/2403.05419](https://arxiv.org/abs/2403.05419)
3. Few-shot AD: [https://arxiv.org/abs/2210.16255](https://arxiv.org/abs/2210.16255)

## 许可

本项目仅供研究和学习使用。
