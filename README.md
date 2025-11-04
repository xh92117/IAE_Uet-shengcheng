# 隧道缺陷图像生成系统

基于条件扩散模型（Conditional Diffusion Model）的图像生成系统，用于波速反演图像的缺陷检测数据增强。

> **📌 首次使用提示**: 运行 `py organize_files.py` 完成项目文件组织！详见 [ORGANIZE_INSTRUCTIONS.md](ORGANIZE_INSTRUCTIONS.md)

## 🚀 快速开始

### 1. 环境配置

#### 安装依赖

```bash
# 安装Python依赖包
pip install -r requirements.txt

# 如果有NVIDIA GPU（推荐）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 如果只有CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

#### 系统要求

- **Python**: 3.8-3.10
- **推荐GPU**: NVIDIA RTX 3060+ (8GB显存)
- **最低内存**: 16GB RAM
- **硬盘空间**: 10GB+

### 2. 配置参数

编辑 `config.py` 文件，根据您的GPU显存调整参数：

```python
# 图像尺寸
IMAGE_SIZE = 512  # 256/512/1024

# 批大小（根据显存调整）
BATCH_SIZE = 4    # 8GB显存建议2-4
                  # 16GB显存建议4-8

# 训练轮数
NUM_EPOCHS = 300  # 快速测试可设为10-50

# 生成配置
MIN_SAMPLES_PER_CLASS = 100  # 每个类别最少样本数
TARGET_BALANCE_RATIO = 0.8   # 目标平衡比例
```

### 3. 开始使用

#### 方式一：一键运行（推荐）

```bash
# 完整流程（数据分析 → 训练 → 生成 → 合并）
py scripts/quick_start.py --mode all --epochs 300
```

#### 方式二：分步执行

```bash
# 步骤1：分析数据
py scripts/data_analyzer.py

# 步骤2：训练模型（需要12-20小时，GPU）
py scripts/train.py

# 步骤3：生成图像
py scripts/generate.py --checkpoint checkpoints/best_model.pt

# 步骤4：可视化检查
py scripts/visualize.py --mode compare

# 步骤5：合并数据集
py scripts/merge_dataset.py

# 步骤6：训练YOLO（需先安装ultralytics）
pip install ultralytics
yolo detect train data=merged_dataset/dataset.yaml model=yolov8n.pt epochs=100
```

## 📁 项目结构

```
.
├── config.py              # 配置文件（重要：需要根据GPU调整）
├── dataset.py             # 数据加载器
├── requirements.txt       # Python依赖
│
├── models/                # 模型代码
│   ├── unet.py           # UNet网络
│   ├── diffusion.py      # 扩散模型
│   └── condition_encoder.py
│
├── utils/                 # 工具函数
│   └── yolo_utils.py     # YOLO格式处理
│
├── scripts/               # 执行脚本
│   ├── train.py          # 训练
│   ├── generate.py       # 生成
│   ├── data_analyzer.py  # 数据分析
│   ├── visualize.py      # 可视化
│   ├── merge_dataset.py  # 数据合并
│   └── quick_start.py    # 一键运行
│
├── docs/                  # 详细文档
│   ├── USAGE_GUIDE.md    # 使用指南
│   ├── TECHNICAL_REPORT.md  # 技术报告
│   ├── PROJECT_SUMMARY.md   # 项目总结
│   └── 项目说明.md
│
├── images/                # 原始图像
├── labels/                # 原始标注（YOLO格式）
│   └── classes.txt       # 类别文件（6个类别）
│
└── generated/             # 生成的数据（运行后生成）
    ├── images/
    └── labels/
```

## ⚙️ 重要配置说明

### GPU显存配置

根据您的GPU显存，在`config.py`中设置：

| GPU显存 | IMAGE_SIZE | BATCH_SIZE |
|---------|------------|------------|
| 8GB     | 512        | 2-3        |
| 16GB    | 512        | 4-8        |
| 24GB+   | 512        | 8-16       |
| 无GPU   | 256        | 1-2（很慢）|

### 生成策略配置

```python
# 在config.py中设置
BALANCE_STRATEGY = "inverse_frequency"  # 少数类生成更多
MIN_SAMPLES_PER_CLASS = 100            # 每类最少样本数
TARGET_BALANCE_RATIO = 0.8             # 达到最多类的80%
```

## 📊 预期效果

- **数据增强**: 从56张增加到200+张（约257%增长）
- **检测精度**: YOLO mAP 提升 7-13%
- **少数类精度**: Recall 提升 20-25%

## ⏱️ 时间成本

| 步骤 | GPU (RTX 3060) | CPU |
|------|----------------|-----|
| 数据分析 | 1分钟 | 1分钟 |
| 模型训练 | 12-20小时 | ~200小时 |
| 数据生成 | 10-30分钟 | 2-4小时 |
| 数据合并 | 1分钟 | 1分钟 |

## ⚠️ 常见问题

### Q: CUDA out of memory 错误？
**A**: 在`config.py`中减小`BATCH_SIZE`或`IMAGE_SIZE`

```python
BATCH_SIZE = 2  # 或1
IMAGE_SIZE = 256  # 从512降到256
```

### Q: 没有GPU可以运行吗？
**A**: 可以，但训练会很慢（约200小时）。建议使用云GPU服务。

### Q: 训练要多久？
**A**: 
- GPU (RTX 3060)：12-20小时
- 快速测试（10 epochs）：30-60分钟

### Q: 生成的图像质量不好？
**A**: 
1. 增加训练轮数到300-500
2. 增加采样步数：`SAMPLING_STEPS = 100`
3. 检查是否使用了最佳模型检查点

## 📚 详细文档

- **使用指南**: [docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md) - 完整操作指南和参数调优
- **技术报告**: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) - 技术方案和创新点
- **项目总结**: [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md) - 交付内容和功能列表
- **项目说明**: [docs/项目说明.md](docs/项目说明.md) - 中文说明文档

## 🔍 监控训练

```bash
# 启动TensorBoard查看训练过程
tensorboard --logdir logs

# 浏览器访问
http://localhost:6006
```

## 💡 快速测试

如果想快速验证环境配置：

```bash
# 快速训练测试（10轮）
py scripts/quick_start.py --mode train --epochs 10

# 查看原始数据
py scripts/visualize.py --mode original
```

## 📦 文件组织

**首次使用请先运行**：
```bash
py organize_files.py
```

这将自动组织项目文件：
- 文档移至 `docs/` 目录
- 脚本移至 `scripts/` 目录
- 配置保留在根目录

详细说明见 [ORGANIZE_INSTRUCTIONS.md](ORGANIZE_INSTRUCTIONS.md)

## 📧 技术支持

遇到问题？查看：
1. [docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md) 中的常见问题部分
2. 代码中的注释（中英文双语）
3. config.py中的参数说明

## 📄 许可证

本项目用于学术研究和项目申报。

---

**重要提示**：
1. **首次使用**: 运行 `py organize_files.py` 组织文件结构
2. **数据分析**: 运行 `py scripts/data_analyzer.py` 了解数据分布  
3. **配置调整**: 根据GPU配置调整 `config.py`
4. **GPU推荐**: 建议使用GPU训练，CPU会非常慢

**下一步**: 
- 文件组织说明: [ORGANIZE_INSTRUCTIONS.md](ORGANIZE_INSTRUCTIONS.md)
- 详细使用指南: [docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md)
