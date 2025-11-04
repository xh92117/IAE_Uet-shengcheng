# Scripts 目录

本目录包含所有执行脚本。

## 📝 脚本列表

### 主要脚本

1. **train.py** - 训练脚本
   ```bash
   py scripts/train.py
   py scripts/train.py --resume checkpoints/checkpoint_epoch_100.pt
   ```

2. **generate.py** - 生成脚本
   ```bash
   py scripts/generate.py --checkpoint checkpoints/best_model.pt
   py scripts/generate.py --checkpoint checkpoints/best_model.pt --analyze
   ```

3. **data_analyzer.py** - 数据分析（需从根目录复制）
   ```bash
   py scripts/data_analyzer.py
   ```

4. **visualize.py** - 可视化工具（需从根目录复制）
   ```bash
   py scripts/visualize.py --mode original
   py scripts/visualize.py --mode generated
   py scripts/visualize.py --mode compare
   ```

5. **merge_dataset.py** - 数据合并（需从根目录复制）
   ```bash
   py scripts/merge_dataset.py
   ```

6. **quick_start.py** - 一键运行（需从根目录复制）
   ```bash
   py scripts/quick_start.py --mode all --epochs 300
   ```

## 💡 使用提示

所有脚本已添加路径处理，可以从scripts目录直接运行：

```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

这样可以正确导入根目录的模块（config, dataset, models, utils）。

## 🔍 如果脚本不存在

如果某些脚本文件还在根目录，请手动移动：

1. 打开根目录
2. 找到对应的.py文件
3. 剪切并粘贴到scripts/目录
4. 在文件开头添加路径处理代码（参考train.py）

## ✅ 已创建的脚本

- ✓ train.py - 完整的训练脚本
- ✓ generate.py - 完整的生成脚本

## 📋 待创建的脚本

其他脚本（data_analyzer.py, visualize.py等）由于已在根目录存在完整版本，建议：

1. 直接从根目录运行：`py data_analyzer.py`
2. 或手动复制到scripts/目录并添加路径处理代码


