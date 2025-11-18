# 训练初始化与配置指南

## 📋 目录
1. [如何指定学生模型](#1-如何指定学生模型)
2. [显存受限的训练策略](#2-显存受限的训练策略)
3. [完整配置示例](#3-完整配置示例)
4. [常见问题](#4-常见问题)

---

## 1. 如何指定学生模型

### 1.1 基础配置

学生模型在 `config.py` 的 `model_config` 中指定：

```python
from training.config import create_training_config

config = create_training_config(
    # 种群设置
    num_students=4,
    
    # 学生模型配置
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',  # 或其他模型
        'model_path': '/path/to/your/model',        # 本地模型路径（可选）
        'device_map': 'auto',                       # 设备映射策略
        'load_in_8bit': False,                      # 是否使用8bit量化
        'load_in_4bit': False,                      # 是否使用4bit量化
        'torch_dtype': 'float16',                   # 数据类型
        'trust_remote_code': True,                  # 是否信任远程代码
    },
    
    # 其他配置...
)
```

### 1.2 支持的模型类型

训练系统支持以下几种学生模型：

#### A. 使用预训练的 VLM（视觉-语言模型）

```python
# 示例1: Qwen2-VL
model_config = {
    'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
    'model_path': None,  # 自动从 HuggingFace 下载
    'torch_dtype': 'float16',
}

# 示例2: LLaVA
model_config = {
    'model_name': 'llava-hf/llava-1.5-7b-hf',
    'model_path': None,
    'torch_dtype': 'bfloat16',
}

# 示例3: 使用本地模型
model_config = {
    'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
    'model_path': '/data/models/qwen2-vl-7b',  # 本地路径
    'torch_dtype': 'float16',
}
```

#### B. 使用自定义的 Mobile-Agent-v3 组件

如果您想直接使用已有的 Mobile-Agent-v3：

```python
model_config = {
    'type': 'mobile_agent_v3',  # 指定类型
    'api_key': 'your-api-key',
    'base_url': 'http://localhost:8000/v1',  # vLLM 服务地址
    'model_name': 'Qwen2-VL-7B-Instruct',
}
```

---

## 2. 显存受限的训练策略

### 2.1 问题说明

如果您的 GPU 显存有限（例如单卡 24GB），**无法同时加载 4 个学生模型**，可以使用**串行执行模式**。

### 2.2 串行执行模式配置

```python
config = create_training_config(
    num_students=4,
    
    # 🔑 关键配置：启用串行模式
    execution_mode='sequential',  # 'parallel' 或 'sequential'
    
    # 串行模式的额外配置
    sequential_config={
        'clear_cache_after_each': True,    # 每个学生执行后清理缓存
        'unload_model_after_each': True,   # 每个学生执行后卸载模型
        'gpu_utilization': 0.9,            # GPU 利用率
    },
    
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'load_in_8bit': True,              # 使用 8bit 量化节省显存
        'torch_dtype': 'float16',
    },
)
```

### 2.3 显存优化技巧

#### 技巧1: 使用量化

```python
model_config = {
    'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
    'load_in_8bit': True,   # 8bit 量化（推荐）
    # 或
    'load_in_4bit': True,   # 4bit 量化（更激进）
}
```

| 量化方式 | 显存占用 | 精度影响 | 推荐场景 |
|---------|---------|---------|---------|
| FP16 | 14GB | 无 | 显存充足 |
| 8bit | 7GB | 很小 | ✅ 推荐 |
| 4bit | 3.5GB | 较小 | 显存极限 |

#### 技巧2: 梯度累积

```python
config = create_training_config(
    num_students=4,
    execution_mode='sequential',
    
    # 梯度累积配置
    gradient_accumulation_steps=4,  # 累积4步后更新
    effective_batch_size=16,        # 有效批量大小 = num_students * accumulation
)
```

#### 技巧3: 使用 CPU 卸载

```python
model_config = {
    'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
    'device_map': 'auto',           # 自动设备映射
    'offload_folder': './offload',  # CPU 卸载目录
    'offload_state_dict': True,     # 卸载状态字典到 CPU
}
```

### 2.4 完整的显存受限训练示例

```python
from training import UnifiedTrainer, create_training_config
import torch

# 配置
config = create_training_config(
    # 种群设置
    num_students=4,
    execution_mode='sequential',  # 🔑 串行模式
    
    # 模型配置（显存优化）
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'model_path': '/data/models/qwen2-vl-7b',
        'load_in_8bit': True,              # 8bit 量化
        'torch_dtype': 'float16',
        'device_map': 'auto',
        'max_memory': {0: "20GB"},         # 限制最大显存使用
    },
    
    # 串行执行配置
    sequential_config={
        'clear_cache_after_each': True,
        'unload_model_after_each': True,
        'show_progress': True,
    },
    
    # 梯度累积
    gradient_accumulation_steps=4,
    
    # 训练配置
    learning_rate=5e-6,  # 较小学习率更稳定
    max_epochs=50,
    tasks_per_epoch=5,   # 减少每轮任务数
    max_steps=15,        # 减少最大步数
    
    # 教师配置（使用API避免加载额外模型）
    teacher_model='gpt-4',
    api_key='your-api-key',
)

# 初始化训练器
trainer = UnifiedTrainer(
    config=config,
    save_dir='./checkpoints',
    log_dir='./logs'
)

# 准备任务和环境
task_pool = [...]  # 您的任务列表
env_pool = [...]   # 环境池（串行模式只需1个环境，会复用）

# 开始训练
trainer.train(
    task_pool=task_pool,
    env_pool=env_pool,
    num_epochs=50,
    tasks_per_epoch=5
)
```

---

## 3. 完整配置示例

### 3.1 场景1: 高性能训练（多卡/大显存）

```python
# 适用于: 4x A100 (80GB) 或类似配置
config = create_training_config(
    num_students=8,                      # 更多学生
    execution_mode='parallel',           # 并行执行
    
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'torch_dtype': 'bfloat16',       # BF16 精度
        'device_map': 'balanced',        # 跨多卡平衡
    },
    
    learning_rate=1e-5,
    max_epochs=100,
    tasks_per_epoch=20,
    
    lambda_kd=0.5,
    teacher_model='gpt-4',
)
```

### 3.2 场景2: 中等配置（单卡 24GB-40GB）

```python
# 适用于: RTX 3090/4090, A6000
config = create_training_config(
    num_students=4,
    execution_mode='sequential',         # 串行执行
    
    model_config={
        'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'load_in_8bit': True,            # 8bit 量化
        'torch_dtype': 'float16',
        'max_memory': {0: "20GB"},
    },
    
    sequential_config={
        'clear_cache_after_each': True,
        'unload_model_after_each': True,
    },
    
    gradient_accumulation_steps=2,
    learning_rate=5e-6,
    max_epochs=50,
    tasks_per_epoch=10,
)
```

### 3.3 场景3: 低配置（单卡 16GB 以下）

```python
# 适用于: RTX 3070, RTX 4060 Ti
config = create_training_config(
    num_students=2,                      # 减少学生数
    execution_mode='sequential',
    
    model_config={
        'model_name': 'Qwen/Qwen2-VL-2B-Instruct',  # 使用更小模型
        'load_in_4bit': True,            # 4bit 量化
        'torch_dtype': 'float16',
        'max_memory': {0: "14GB"},
    },
    
    sequential_config={
        'clear_cache_after_each': True,
        'unload_model_after_each': True,
    },
    
    gradient_accumulation_steps=8,       # 更多累积步骤
    learning_rate=1e-6,                  # 更小学习率
    max_epochs=30,
    tasks_per_epoch=5,
    max_steps=10,
    
    # 使用更便宜的教师模型
    teacher_model='gpt-3.5-turbo',
)
```

### 3.4 场景4: 使用 API 服务（vLLM）

```python
# 模型在远程 vLLM 服务上，本地无需加载
config = create_training_config(
    num_students=4,
    execution_mode='api',                # API 模式
    
    model_config={
        'type': 'api',
        'api_key': 'your-vllm-api-key',
        'base_url': 'http://your-server:8000/v1',
        'model_name': 'Qwen2-VL-7B-Instruct',
    },
    
    # API 模式无显存限制，可以更激进
    learning_rate=1e-5,
    max_epochs=100,
    tasks_per_epoch=20,
)
```

---

## 4. 常见问题

### Q1: 如何检查我的显存是否够用？

```python
import torch

print(f"GPU 数量: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"  总显存: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    print(f"  已用显存: {torch.cuda.memory_allocated(i) / 1e9:.2f} GB")
    print(f"  缓存显存: {torch.cuda.memory_reserved(i) / 1e9:.2f} GB")
```

### Q2: 串行模式会更慢吗？

是的，串行模式会慢约 4 倍（如果有 4 个学生）。但优点是：
- ✅ 可以在显存受限的机器上训练
- ✅ 避免 OOM 错误
- ✅ 更稳定

**时间对比**:
- 并行模式: 1 epoch ≈ 10 分钟
- 串行模式: 1 epoch ≈ 40 分钟

### Q3: 可以混合使用并行和串行吗？

可以！例如 4 个学生，2 个并行：

```python
config = create_training_config(
    num_students=4,
    execution_mode='mixed',              # 混合模式
    
    mixed_config={
        'parallel_groups': 2,            # 2个学生一组，并行执行
        'clear_cache_between_groups': True,
    },
)
```

### Q4: 如何监控显存使用？

在训练脚本中添加：

```python
import torch

def log_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

# 在训练循环中调用
trainer.on_iteration_end = log_gpu_memory
```

### Q5: 训练中途 OOM 怎么办？

1. **立即清理**:
```python
import torch
import gc

torch.cuda.empty_cache()
gc.collect()
```

2. **减小配置**:
```python
# 减少批量大小
config['kd_batch_size'] = 8  # 原来 16

# 减少最大步数
config['max_steps'] = 10  # 原来 25

# 启用梯度检查点
config['gradient_checkpointing'] = True
```

3. **使用更激进的量化**:
```python
model_config['load_in_4bit'] = True
```

### Q6: 如何在训练前测试配置？

```python
from training import UnifiedTrainer, create_training_config

config = create_training_config(...)
trainer = UnifiedTrainer(config)

# 测试单次迭代
trainer.test_single_iteration(
    task="Open YouTube",
    env=test_env
)
```

---

## 5. 推荐配置速查表

| 显存 | 推荐配置 | 学生数 | 模式 | 量化 | 训练时间/epoch |
|-----|---------|-------|------|------|---------------|
| 80GB+ | 高性能 | 8 | parallel | FP16 | ~10 min |
| 40GB | 标准 | 4 | parallel | FP16 | ~15 min |
| 24GB | 优化 | 4 | sequential | 8bit | ~40 min |
| 16GB | 节约 | 2 | sequential | 8bit | ~30 min |
| 12GB | 极限 | 2 | sequential | 4bit | ~35 min |

---

## 6. 完整初始化脚本模板

```python
#!/usr/bin/env python3
"""
Mobile-Agent-v3 训练初始化脚本
根据您的硬件配置自动选择最优策略
"""

import torch
from training import UnifiedTrainer, create_training_config

def get_gpu_memory():
    """获取 GPU 显存信息"""
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.get_device_properties(0).total_memory / 1e9

def create_optimal_config():
    """根据硬件自动创建最优配置"""
    gpu_memory = get_gpu_memory()
    
    if gpu_memory >= 80:
        # 高性能配置
        return create_training_config(
            num_students=8,
            execution_mode='parallel',
            model_config={
                'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
                'torch_dtype': 'bfloat16',
            },
            learning_rate=1e-5,
            max_epochs=100,
        )
    elif gpu_memory >= 40:
        # 标准配置
        return create_training_config(
            num_students=4,
            execution_mode='parallel',
            model_config={
                'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
                'torch_dtype': 'float16',
            },
            learning_rate=5e-6,
            max_epochs=50,
        )
    elif gpu_memory >= 24:
        # 优化配置（串行）
        return create_training_config(
            num_students=4,
            execution_mode='sequential',
            model_config={
                'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
                'load_in_8bit': True,
                'torch_dtype': 'float16',
            },
            sequential_config={
                'clear_cache_after_each': True,
                'unload_model_after_each': True,
            },
            gradient_accumulation_steps=2,
            learning_rate=5e-6,
            max_epochs=50,
        )
    else:
        # 低配置（串行 + 4bit）
        return create_training_config(
            num_students=2,
            execution_mode='sequential',
            model_config={
                'model_name': 'Qwen/Qwen2-VL-2B-Instruct',
                'load_in_4bit': True,
                'torch_dtype': 'float16',
            },
            sequential_config={
                'clear_cache_after_each': True,
                'unload_model_after_each': True,
            },
            gradient_accumulation_steps=8,
            learning_rate=1e-6,
            max_epochs=30,
        )

def main():
    # 显示硬件信息
    gpu_memory = get_gpu_memory()
    print(f"检测到 GPU 显存: {gpu_memory:.2f} GB")
    
    # 创建最优配置
    config = create_optimal_config()
    print(f"使用配置:")
    print(f"  - 学生数: {config['num_students']}")
    print(f"  - 执行模式: {config.get('execution_mode', 'parallel')}")
    print(f"  - 模型: {config['model_config']['model_name']}")
    
    # 初始化训练器
    trainer = UnifiedTrainer(config)
    
    # 准备数据
    task_pool = [...]  # 您的任务
    env_pool = [...]   # 您的环境
    
    # 开始训练
    trainer.train(task_pool, env_pool)

if __name__ == "__main__":
    main()
```

---

## 7. 下一步

- 阅读 [QUICKSTART.md](QUICKSTART.md) 快速开始
- 查看 [README.md](README.md) 了解完整功能
- 运行 `python training/test_pipeline.py` 测试环境

祝训练顺利！🚀

