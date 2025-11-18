# 快速开始指南

## 🎯 您想要什么？

### 场景 A: 我有充足的显存（单卡 40GB+ 或多卡）

```bash
# 使用并行训练配置
python training/example_train.py
```

配置文件：
```python
from training import create_training_config

config = create_training_config(
    num_students=4,
    execution_mode='parallel',  # 并行执行
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'torch_dtype': 'float16',
    }
)
```

---

### 场景 B: 我的显存有限（单卡 24GB 以下）⭐

```bash
# 使用串行训练配置
python training/example_sequential_train.py
```

配置文件：
```python
from training import create_training_config

config = create_training_config(
    num_students=4,
    execution_mode='sequential',  # 🔑 串行执行
    sequential_config={
        'clear_cache_after_each': True,
        'unload_model_after_each': True,
    },
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'load_in_8bit': True,  # 8bit 量化
        'torch_dtype': 'float16',
        'max_memory': {0: "20GB"},
    }
)
```

**关键区别**：
- `execution_mode='sequential'` - 学生逐个执行
- `load_in_8bit=True` - 使用 8bit 量化
- `sequential_config` - 自动清理显存

---

### 场景 C: 我想使用 vLLM API 服务

```python
config = create_training_config(
    num_students=4,
    execution_mode='api',
    model_config={
        'type': 'api',
        'api_key': 'your-vllm-api-key',
        'base_url': 'http://your-server:8000/v1',
        'model_name': 'Qwen2-VL-7B-Instruct',
    }
)
```

---

## 📋 完整的训练流程

### 步骤 1: 安装依赖

```bash
cd training
pip install -r requirements.txt
```

### 步骤 2: 选择配置

查看所有预设配置：

```python
# training/configs_examples.py 包含7种预设配置

from training.configs_examples import (
    config_high_performance,      # 高性能多卡
    config_single_gpu_optimized,  # 单卡优化 ⭐ 推荐
    config_low_memory,             # 低显存
    config_vllm_api,               # API 模式
    config_mobile_agent_v3,        # 使用现有 MA3
    config_progressive_training,   # 渐进式训练
    config_debug,                  # 调试模式
)

# 示例：使用单卡优化配置
config = config_single_gpu_optimized()
```

### 步骤 3: 创建训练脚本

创建 `my_train.py`：

```python
from training import UnifiedTrainer
from training.configs_examples import config_single_gpu_optimized

# 1. 加载配置
config = config_single_gpu_optimized()

# 2. 修改配置（可选）
config['api_key'] = 'your-api-key-here'
config['max_epochs'] = 50

# 3. 初始化训练器
trainer = UnifiedTrainer(config)

# 4. 准备数据
task_pool = [
    "Open YouTube and search for videos",
    "Create a note",
    # ... 更多任务
]
env_pool = [...]  # 您的环境

# 5. 开始训练
trainer.train(task_pool, env_pool)
```

### 步骤 4: 运行训练

```bash
python my_train.py
```

### 步骤 5: 监控训练

```bash
tensorboard --logdir=./logs
```

---

## ⚙️ 关键配置说明

### 1. 指定学生模型

```python
model_config={
    # 方式 1: HuggingFace 模型（自动下载）
    'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
    'model_path': None,
    
    # 方式 2: 本地模型
    'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
    'model_path': '/data/models/qwen2-vl-7b',
    
    # 方式 3: vLLM API
    'type': 'api',
    'base_url': 'http://localhost:8000/v1',
    'model_name': 'Qwen2-VL-7B-Instruct',
}
```

### 2. 显存优化选项

```python
model_config={
    # 量化选项
    'load_in_8bit': True,   # 减少 50% 显存
    'load_in_4bit': True,   # 减少 75% 显存
    
    # 数据类型
    'torch_dtype': 'float16',   # 或 'bfloat16', 'float32'
    
    # 显存限制
    'max_memory': {0: "20GB"},  # 限制最大使用
    
    # 设备映射
    'device_map': 'auto',       # 自动分配
}
```

### 3. 串行 vs 并行

| 特性 | 并行模式 | 串行模式 |
|------|---------|---------|
| 执行方式 | 同时执行所有学生 | 逐个执行学生 |
| 显存占用 | 高（4个学生 = 4x 显存） | 低（始终只有1个学生） |
| 训练速度 | 快 | 慢（约 4 倍） |
| 适用场景 | 多卡/大显存 | 单卡/小显存 |

**配置**：
```python
# 并行模式
config = create_training_config(
    execution_mode='parallel',
    num_students=4,
)

# 串行模式
config = create_training_config(
    execution_mode='sequential',
    num_students=4,
    sequential_config={
        'clear_cache_after_each': True,
        'unload_model_after_each': True,
    }
)
```

---

## 📊 显存使用估算

| 模型 | 量化 | 单个学生显存 | 4学生并行 | 4学生串行 |
|------|------|-------------|----------|----------|
| Qwen2-VL-7B | FP16 | ~14GB | ~56GB | ~14GB |
| Qwen2-VL-7B | 8bit | ~7GB | ~28GB | ~7GB |
| Qwen2-VL-7B | 4bit | ~3.5GB | ~14GB | ~3.5GB |
| Qwen2-VL-2B | FP16 | ~4GB | ~16GB | ~4GB |
| Qwen2-VL-2B | 8bit | ~2GB | ~8GB | ~2GB |

**推荐配置**：
- 80GB+: Qwen2-VL-7B FP16 + 并行
- 40GB: Qwen2-VL-7B FP16 + 并行
- 24GB: Qwen2-VL-7B 8bit + 串行 ⭐
- 16GB: Qwen2-VL-2B 8bit + 串行
- 12GB: Qwen2-VL-2B 4bit + 串行

---

## 🔧 常见问题

### Q: 如何检查我的显存？

```python
import torch
if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU 显存: {gpu_memory:.1f} GB")
```

### Q: 训练时 OOM（显存不足）怎么办？

1. 切换到串行模式：`execution_mode='sequential'`
2. 启用量化：`load_in_8bit=True`
3. 减少学生数：`num_students=2`
4. 使用更小的模型：`Qwen2-VL-2B-Instruct`
5. 减小批量大小：`kd_batch_size=4`

### Q: 串行模式会慢多少？

大约慢 `num_students` 倍。例如 4 个学生，串行模式慢 4 倍。

但优点是：
- ✅ 可以在显存受限的机器上训练
- ✅ 避免 OOM 错误
- ✅ 更稳定

### Q: 可以混合使用并行和串行吗？

可以！使用混合模式：

```python
config = create_training_config(
    execution_mode='mixed',
    mixed_config={
        'parallel_groups': 2,  # 2个学生一组
    }
)
```

这会将 4 个学生分成 2 组，每组 2 个学生并行执行。

---

## 📚 相关文档

- **详细配置指南**: [INITIALIZATION_GUIDE.md](INITIALIZATION_GUIDE.md)
- **配置示例集合**: [configs_examples.py](configs_examples.py)
- **完整技术文档**: [README.md](README.md)
- **快速入门**: [QUICKSTART.md](QUICKSTART.md)

---

## 🚀 推荐的学习路径

1. **第一步**: 阅读本文档（GETTING_STARTED.md）
2. **第二步**: 运行测试脚本
   ```bash
   python training/test_pipeline.py
   ```
3. **第三步**: 尝试调试配置
   ```bash
   # 修改 configs_examples.py 中的 config_debug()
   python -c "from training.configs_examples import config_debug; config_debug()"
   ```
4. **第四步**: 运行示例训练
   ```bash
   python training/example_sequential_train.py
   ```
5. **第五步**: 创建自己的训练脚本

---

## 💡 最佳实践

### 1. 从小规模开始

```python
# 先用调试配置测试
config = config_debug()
config['max_epochs'] = 2
config['tasks_per_epoch'] = 2
```

### 2. 渐进式增加规模

```python
# 阶段 1: 小规模测试
config['num_students'] = 2
config['max_epochs'] = 5

# 阶段 2: 中等规模
config['num_students'] = 4
config['max_epochs'] = 20

# 阶段 3: 完整训练
config['num_students'] = 4
config['max_epochs'] = 100
```

### 3. 监控显存使用

```python
def log_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        print(f"GPU Memory: {allocated:.2f}GB")

# 在训练循环中定期调用
```

---

祝训练顺利！🎉

如有问题，请查阅完整文档或提交 Issue。

