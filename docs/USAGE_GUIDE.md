# 详细使用指南

## 目录

1. [系统要求](#系统要求)
2. [安装步骤](#安装步骤)
3. [数据准备](#数据准备)
4. [完整流程](#完整流程)
5. [参数调优](#参数调优)
6. [常见问题](#常见问题)

## 系统要求

### 硬件要求

**最低配置**：
- CPU: Intel i5 或 AMD Ryzen 5
- 内存: 16GB RAM
- 存储: 10GB 可用空间
- GPU: 可选，但强烈推荐（训练速度提升10-50倍）

**推荐配置**：
- CPU: Intel i7/i9 或 AMD Ryzen 7/9
- 内存: 32GB RAM
- 存储: 50GB 可用空间（SSD推荐）
- GPU: NVIDIA GPU 8GB+ 显存（如RTX 3070/4060 或更高）

### 软件要求

- Python 3.8-3.10
- CUDA 11.7+ (如果使用GPU)
- Windows/Linux/macOS

## 安装步骤

### 1. 安装Python环境

**使用Anaconda（推荐）**：

```bash
# 下载并安装Anaconda
# https://www.anaconda.com/download

# 创建虚拟环境
conda create -n tunnel_gen python=3.9
conda activate tunnel_gen
```

**使用系统Python**：

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 2. 安装依赖包

```bash
# 基础依赖
pip install -r requirements.txt

# GPU支持（如果有NVIDIA GPU）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. 验证安装

```python
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU设备: {torch.cuda.get_device_name(0)}")
```

##数据准备

### 1. 数据格式要求

您的数据应该已经是YOLO格式：

```
项目根目录/
├── images/          # 图像文件
│   ├── image1.png
│   ├── image2.png
│   └── ...
└── labels/          # 标注文件
    ├── classes.txt  # 类别列表
    ├── image1.png.txt  # 对应的标注
    ├── image2.png.txt
    └── ...
```

### 2. 标注格式

每个标注文件包含多行，每行格式为：

```
class_id x_center y_center width height
```

例如：
```
0 0.450610 0.706621 0.186459 0.280822
1 0.413430 0.886986 0.105438 0.079909
```

- 所有坐标都是归一化的（0-1之间）
- `class_id` 对应 `classes.txt` 中的行号（从0开始）

### 3. 类别文件

`labels/classes.txt` 示例：

```
ch
ms
tk
qh
bms
kd
```

每行一个类别名称。

## 完整流程

### 方式一：使用快速入门脚本（推荐）

```bash
# 分析数据
python scripts/quick_start.py --mode analyze

# 训练（快速测试用10轮）
python scripts/quick_start.py --mode train --epochs 10

# 训练（完整训练用300轮）
python scripts/quick_start.py --mode train --epochs 300

# 生成数据
python scripts/quick_start.py --mode generate --checkpoint checkpoints/best_model.pt

# 合并数据集
python scripts/quick_start.py --mode merge

# 一键完成所有步骤（需要很长时间）
python scripts/quick_start.py --mode all --epochs 300
```

### 方式二：手动执行每个步骤

#### 步骤1：数据分析

```bash
python scripts/data_analyzer.py
```

输出：
- `data_statistics.json` - 详细统计信息
- `class_distribution.png` - 类别分布图

#### 步骤2：训练模型

```bash
python scripts/train.py
```

**从检查点恢复**：
```bash
python scripts/train.py --resume checkpoints/checkpoint_epoch_100.pt
```

**监控训练**（另开终端）：
```bash
tensorboard --logdir logs
# 然后访问 http://localhost:6006
```

#### 步骤3：生成平衡数据集

```bash
python scripts/generate.py --checkpoint checkpoints/best_model.pt
```

#### 步骤4：可视化结果

```bash
# 查看原始数据
python scripts/visualize.py --mode original --num_samples 16

# 查看生成数据
python scripts/visualize.py --mode generated --num_samples 16

# 对比原始和生成
python scripts/visualize.py --mode compare --num_samples 8
```

#### 步骤5：合并数据集

```bash
python scripts/merge_dataset.py
```

#### 步骤6：训练YOLO模型

```bash
# 安装YOLOv8
pip install ultralytics

# 训练
yolo detect train \
    data=merged_dataset/dataset.yaml \
    model=yolov8n.pt \
    epochs=100 \
    imgsz=640 \
    batch=16
```

## 参数调优

### 训练参数调整

编辑 `config.py`：

#### 1. 基础参数

```python
# 图像尺寸（越大质量越好，但需要更多显存）
IMAGE_SIZE = 512  # 可选：256, 512, 1024

# 批大小（根据显存调整）
BATCH_SIZE = 4    # 8GB显存: 2-4, 16GB显存: 4-8, 24GB+: 8-16

# 训练轮数
NUM_EPOCHS = 300  # 快速测试: 10-50, 正常训练: 200-500
```

#### 2. 模型容量

```python
# UNet通道数（越大模型越强，但越慢）
UNET_CHANNELS = [64, 128, 256, 512]  # 小模型: [32, 64, 128, 256]
                                     # 大模型: [96, 192, 384, 768]

# 条件向量维度
CONDITION_DIM = 256  # 可选：128, 256, 512
```

## 常见问题

### Q1: 训练时出现 "CUDA out of memory"

**解决方案**：
```python
# 方法1：减小批大小
BATCH_SIZE = 1 或 2

# 方法2：减小图像尺寸
IMAGE_SIZE = 256

# 方法3：使用CPU训练（很慢）
DEVICE = "cpu"
```

### Q2: 没有GPU可以运行吗？
**答**：可以，但训练会非常慢（约200小时）。建议使用云GPU服务。

### Q3: 生成的图像质量不好？
**答**：可能的原因和解决方案：
- 训练轮数不够 → 增加到300-500轮
- 采样步数太少 → 增加到100步
- 模型容量不够 → 增大UNET_CHANNELS

详细问题请查看完整文档。


