# Unified Gradient Training Pipeline for Mobile-Agent-v3

这是一个**独立的统一梯度闭环训练系统**，结合了 GRPO（Group Relative Policy Optimization）和知识蒸馏（Knowledge Distillation），用于高效训练 Mobile-Agent-v3 智能体种群。

> **架构说明**: 本训练模块位于项目根目录 (`training/`)，作为独立模块可以灵活地训练不同版本和实现的 Mobile-Agent。详见 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)。

## 核心思想

通过单一的统一损失函数训练多个 Mobile-Agent-v3 实例：

```
L_total = L_GRPO + λ · L_KD
```

- **L_GRPO**: 强化学习损失，基于帕累托排序的轨迹对比学习
- **L_KD**: 知识蒸馏损失，从教师模型提炼的"黄金见解"中学习
- **λ**: 平衡探索（RL）和利用（KD）的超参数

## 系统架构

### 1. 学生种群 (Student Population)
- `k` 个 Mobile-Agent-v3 实例
- 每个学生包含 4 个可训练组件：
  - Manager（规划）
  - Worker（执行）
  - Reflector（反思）
  - Notetaker（记录）

### 2. 教师模型 (Teacher)
- **T_Reflector**: 评估轨迹，生成多目标奖励向量 `[R_perf, R_cost]`
- **T_Curator**: 分析高质量轨迹，提炼"黄金见解"

### 3. 知识库 (Knowledge Base)
- 分类存储三种见解：
  - KB_Manager: 优秀的规划策略
  - KB_Worker: 精准的操作动作
  - KB_Reflector: 准确的结果评估

## 训练流程

### 单次迭代的完整闭环：

```
阶段一：并行探索 (Parallel Exploration)
  └─> k 个学生并行执行相同任务
  └─> 收集 k 份完整轨迹

阶段二：教师评估 (Teacher Evaluation)
  ├─> T_Reflector: 为每份轨迹生成奖励向量 R_vec
  └─> T_Curator: 从高质量轨迹中提炼黄金见解

阶段三：损失计算 (Loss Computation)
  ├─> 计算 L_GRPO (基于 R_vec 的帕累托排序)
  ├─> 计算 L_KD (从 KB 采样进行蒸馏)
  └─> 合并: L_total = L_GRPO + λ · L_KD

阶段四：梯度更新 (Backpropagation)
  └─> L_total.backward()
  └─> 更新所有 k 个学生的权重
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch transformers openai tensorboard tqdm
```

### 2. 配置训练参数

```python
from training.config import create_training_config

config = create_training_config(
    num_students=4,              # 学生数量
    teacher_model='gpt-4',       # 教师模型
    api_key='your-api-key',      # API密钥
    lambda_kd=0.5,               # KD权重
    learning_rate=1e-5,          # 学习率
    max_epochs=100               # 训练轮数
)
```

### 3. 启动训练

```python
from training.trainer import UnifiedTrainer

# 初始化训练器
trainer = UnifiedTrainer(
    config=config,
    save_dir='./checkpoints',
    log_dir='./logs'
)

# 准备任务池和环境
task_pool = [
    "Open YouTube and search for videos",
    "Create a note with title Meeting",
    # ... more tasks
]

env_pool = [create_environment() for _ in range(config['num_students'])]

# 开始训练
trainer.train(
    task_pool=task_pool,
    env_pool=env_pool,
    num_epochs=100,
    tasks_per_epoch=10
)
```

### 4. 运行示例

```bash
# 从项目根目录运行
python training/example_train.py

# 或进入 training 目录
cd training
python example_train.py
```

### 5. 监控训练

```bash
tensorboard --logdir=./logs
```

## 配置参数说明

### 种群设置
- `num_students`: 学生数量 (默认: 4)

### 模型设置
- `model_config`: 基础模型配置
  - `model_name`: 预训练模型名称
  - `vocab_size`: 词表大小
  - `action_dim`: 动作空间维度

### 教师设置
- `teacher_model`: 教师模型名称 (如 'gpt-4')
- `api_key`: API密钥
- `curator_confidence`: 策展人置信度阈值 (默认: 0.7)
- `curator_top_k`: 每次迭代选取的高质量轨迹数 (默认: 3)

### 知识库设置
- `kb_max_size`: 每个组件的KB最大容量 (默认: 10000)
- `kd_batch_size`: KD每批次采样数 (默认: 16)

### 损失设置
- `lambda_kd`: KD损失权重 (默认: 0.5)
- `grpo_config`:
  - `beta`: KL散度系数 (默认: 0.1)
  - `temperature`: 温度参数 (默认: 1.0)
- `kd_config`:
  - `temperature`: 蒸馏温度 (默认: 2.0)
  - `loss_type`: 损失类型 ('kl', 'mse', 'cross_entropy')

### 训练设置
- `learning_rate`: 学习率 (默认: 1e-5)
- `weight_decay`: 权重衰减 (默认: 0.01)
- `max_grad_norm`: 梯度裁剪 (默认: 1.0)
- `max_epochs`: 最大训练轮数 (默认: 100)
- `tasks_per_epoch`: 每轮任务数 (默认: 10)
- `max_steps`: 每个任务最大步数 (默认: 25)
- `save_every`: 保存频率 (默认: 每10轮)

## 文件结构

```
training/
├── __init__.py                 # 模块初始化
├── student_population.py       # 学生种群管理
├── teacher.py                  # 教师模型 (Reflector & Curator)
├── knowledge_base.py           # 知识库系统
├── losses.py                   # 损失函数 (GRPO, KD, Unified)
├── trainer.py                  # 主训练器
├── config.py                   # 配置工具
├── example_train.py            # 训练示例
└── README.md                   # 本文档
```

## 关键特性

### 1. 帕累托排序 (Pareto Ranking)
- 基于多目标奖励向量进行轨迹排序
- 自动识别"赢家"和"输家"轨迹
- 支持性能和效率的平衡优化

### 2. 分类知识蒸馏 (Targeted Distillation)
- Manager学习优秀规划
- Worker学习精准操作
- Reflector学习准确评估

### 3. 统一梯度优化
- 单次反向传播更新所有组件
- 探索与利用的无缝结合
- 高效的种群协同学习

### 4. 持久化知识库
- 高置信度见解长期存储
- 加权采样确保质量
- 支持增量学习

## 性能优化建议

### 1. 选择合适的 λ 值
- λ = 0.0: 纯 GRPO (适合早期探索)
- λ = 0.5: 平衡探索与利用
- λ = 1.0: 侧重知识蒸馏 (适合后期精调)

### 2. 动态调整 λ
```python
# 示例：从探索到利用的渐进策略
lambda_kd = min(0.9, 0.1 + epoch * 0.02)
```

### 3. 批量大小调整
- GPU内存充足：增大 `num_students` 和 `kd_batch_size`
- GPU内存有限：减小批量大小，增加 `tasks_per_epoch`

### 4. 教师模型选择
- 高质量训练：使用 GPT-4
- 成本优化：使用 GPT-3.5-turbo
- 离线训练：预先生成所有评估和见解

## 扩展与自定义

### 1. 自定义奖励函数
在 `teacher.py` 中修改 `TeacherReflector._heuristic_evaluation()`

### 2. 添加新的知识库类型
在 `knowledge_base.py` 中扩展 `KnowledgeBase` 类

### 3. 实现新的损失函数
在 `losses.py` 中创建新的损失类

### 4. 集成真实环境
替换 `example_train.py` 中的 `MockEnv` 为实际的 Android 环境

## 故障排除

### 问题1：GPU内存不足
- 减小 `num_students`
- 减小 `kd_batch_size`
- 使用梯度累积

### 问题2：教师API超时
- 增加重试次数
- 使用本地教师模型
- 批量预处理评估

### 问题3：训练不稳定
- 降低学习率
- 增大 `max_grad_norm`
- 调整 `lambda_kd`

## 引用

如果您使用此训练系统，请引用：

```bibtex
@article{mobile_agent_v3_training,
  title={Unified Gradient Training for Mobile-Agent-v3 with GRPO and Knowledge Distillation},
  author={Your Name},
  year={2025}
}
```

## 许可证

Apache License 2.0

## 联系方式

- Issues: https://github.com/your-repo/issues
- Email: your-email@example.com

