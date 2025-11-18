# Mobile-Agent-v3 统一梯度训练 - 快速入门

> **注意**: 训练模块现在是一个**独立模块**，位于项目根目录 `training/`  
> 这使得它可以灵活地训练任何版本的 Mobile-Agent（android_world_v3, mobile_v3, os_world_v3 等）

## 🚀 10分钟快速开始

### 1. 安装依赖

```bash
cd training
pip install -r requirements.txt
```

或手动安装：

```bash
pip install torch transformers openai tensorboard tqdm numpy pillow
```

### 2. 创建训练脚本

创建 `my_train.py`:

```python
from training.trainer import UnifiedTrainer
from training.config import create_training_config

# 配置
config = create_training_config(
    num_students=4,
    teacher_model='gpt-4',
    api_key='your-openai-api-key',
    base_url='https://api.openai.com/v1',
    lambda_kd=0.5,
    learning_rate=1e-5,
    max_epochs=10
)

# 初始化训练器
trainer = UnifiedTrainer(config=config)

# 准备任务
tasks = ["Open YouTube", "Create note", "Check weather"]
envs = [create_env() for _ in range(4)]

# 开始训练
trainer.train(tasks, envs, num_epochs=10)
```

### 3. 运行训练

```bash
# 从项目根目录运行
python training/my_train.py

# 或进入 training 目录
cd training
python my_train.py
```

### 4. 监控进度

```bash
tensorboard --logdir=./logs
```

## 📊 完整训练示例

```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training import UnifiedTrainer, create_training_config


def main():
    # ============ 配置参数 ============
    config = create_training_config(
        # 学生种群
        num_students=4,
        
        # 教师模型
        teacher_model='gpt-4',
        api_key='sk-YOUR-API-KEY',
        base_url='https://api.openai.com/v1',
        
        # 损失权重
        lambda_kd=0.5,  # 0.0=纯RL, 1.0=纯KD
        
        # 优化器
        learning_rate=1e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        
        # 训练
        max_epochs=100,
        tasks_per_epoch=10,
        max_steps=25,
        
        # 知识库
        kb_max_size=10000,
        kd_batch_size=16,
        
        # 保存
        save_every=5
    )
    
    # ============ 初始化训练器 ============
    trainer = UnifiedTrainer(
        config=config,
        save_dir='./checkpoints',
        log_dir='./logs'
    )
    
    # ============ 准备任务池 ============
    task_pool = [
        # 搜索任务
        "Open YouTube and search for 'AI tutorials'",
        "Search for 'weather in Beijing' in browser",
        "Find 'Italian restaurants' in Maps",
        
        # 创建任务
        "Create a note titled 'Shopping List'",
        "Create a calendar event for tomorrow 2PM",
        "Add alarm for 7:00 AM",
        
        # 操作任务
        "Toggle WiFi in Settings",
        "Adjust screen brightness to 50%",
        "Enable Do Not Disturb mode",
        
        # 复合任务
        "Search BABA stock price and save to notes",
        "Find recipe for pasta and share via message"
    ]
    
    # ============ 创建环境池 ============
    from android_world.env import env_launcher
    
    env_pool = []
    for i in range(config['num_students']):
        env = env_launcher.load_and_setup_env(
            console_port=5554 + i*2,
            adb_path="path/to/adb",
            grpc_port=8554 + i
        )
        env_pool.append(env)
    
    # ============ 开始训练 ============
    try:
        trainer.train(
            task_pool=task_pool,
            env_pool=env_pool,
            num_epochs=config['max_epochs'],
            tasks_per_epoch=config['tasks_per_epoch']
        )
    except KeyboardInterrupt:
        print("Training interrupted - saving checkpoint...")
        trainer._save_checkpoint(trainer.epoch, final=True)
    finally:
        for env in env_pool:
            env.close()
    
    print("Training completed!")


if __name__ == "__main__":
    main()
```

## 🎯 训练策略建议

### 策略1：探索优先 (Early Stage)

```python
config = create_training_config(
    lambda_kd=0.1,  # 低KD权重，侧重探索
    learning_rate=3e-5,  # 较高学习率
    max_epochs=30
)
```

### 策略2：平衡策略 (Middle Stage)

```python
config = create_training_config(
    lambda_kd=0.5,  # 平衡探索与利用
    learning_rate=1e-5,
    max_epochs=50
)
```

### 策略3：精调策略 (Late Stage)

```python
config = create_training_config(
    lambda_kd=0.9,  # 高KD权重，侧重利用
    learning_rate=5e-6,  # 较低学习率
    max_epochs=20
)
```

### 策略4：渐进式训练

```python
for stage, (lambda_kd, lr, epochs) in enumerate([
    (0.1, 3e-5, 30),  # Stage 1: Exploration
    (0.5, 1e-5, 50),  # Stage 2: Balance
    (0.9, 5e-6, 20),  # Stage 3: Exploitation
]):
    config = create_training_config(
        lambda_kd=lambda_kd,
        learning_rate=lr,
        max_epochs=epochs
    )
    
    if stage > 0:
        trainer.load_checkpoint(f"./checkpoints/checkpoint_epoch_{prev_epoch}.pt")
    
    trainer.train(task_pool, env_pool, epochs)
    prev_epoch = trainer.epoch
```

## 🔧 常见配置调整

### GPU内存优化

```python
config = create_training_config(
    num_students=2,  # 减少学生数
    kd_batch_size=8,  # 减小批量
    max_steps=15  # 减少步数
)
```

### 加速训练

```python
config = create_training_config(
    num_students=8,  # 增加并行度
    tasks_per_epoch=20,  # 更多任务
    curator_top_k=5  # 更多高质量样本
)
```

### 提高质量

```python
config = create_training_config(
    teacher_model='gpt-4',  # 使用最强教师
    curator_confidence=0.8,  # 提高置信度阈值
    lambda_kd=0.7,  # 侧重知识蒸馏
    learning_rate=5e-6  # 更小学习率
)
```

## 📈 监控与调试

### TensorBoard可视化

```bash
tensorboard --logdir=./logs --port=6006
```

查看指标：
- `train/total_loss`: 总损失
- `train/grpo_loss`: GRPO损失
- `train/kd_loss`: KD损失
- `kb/manager_size`: Manager知识库大小
- `kb/worker_size`: Worker知识库大小
- `kb/reflector_size`: Reflector知识库大小

### 打印训练统计

```python
# 在训练循环中
stats = trainer.knowledge_base.get_statistics()
print(f"KB Stats: {stats}")

# 查看损失分布
print(f"GRPO: {metrics['grpo_contribution']:.4f}")
print(f"KD: {metrics['kd_contribution']:.4f}")
```

### 检查点恢复

```python
# 从检查点恢复训练
trainer.load_checkpoint("./checkpoints/checkpoint_epoch_50.pt")
trainer.train(task_pool, env_pool, num_epochs=50)  # 继续训练
```

## ⚠️ 故障排除

### 问题1：CUDA OOM

```python
# 解决方案
config['num_students'] = 2
config['kd_batch_size'] = 4
torch.cuda.empty_cache()
```

### 问题2：教师API超时

```python
# 使用更快的教师模型
config['teacher_model'] = 'gpt-3.5-turbo'

# 或增加重试
from training.teacher import TeacherReflector
teacher = TeacherReflector(model_name='gpt-4', max_retries=5)
```

### 问题3：训练不收敛

```python
# 调整学习率
config['learning_rate'] = 5e-6

# 增大梯度裁剪
config['max_grad_norm'] = 0.5

# 调整lambda_kd
config['lambda_kd'] = 0.3
```

### 问题4：知识库不增长

```python
# 降低置信度阈值
config['curator_confidence'] = 0.6

# 增加top_k
config['curator_top_k'] = 5
```

## 📚 更多资源

- 完整文档: `training/README.md`
- 代码示例: `training/example_train.py`
- API参考: 查看各模块的docstrings

## 🎉 完成！

现在你已经掌握了 Mobile-Agent-v3 统一梯度训练系统的基础使用。

开始训练你的第一个智能体种群吧！ 🚀

