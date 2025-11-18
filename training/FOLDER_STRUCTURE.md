# Training 文件夹结构说明

## 📁 完整目录结构

```
training/
├── 📦 核心模块
│   ├── config.py              # 训练配置
│   ├── student_population.py  # 学生模型和轨迹数据结构
│   ├── teacher.py             # 教师模型 (用于奖励)
│   ├── trainer.py             # 训练器
│   ├── losses.py              # 损失函数
│   └── knowledge_base.py      # 知识库
│
├── 🔌 适配器模块
│   └── adapters/
│       ├── __init__.py
│       ├── local_model.py           # 本地模型包装器
│       ├── mobile_v3_adapter.py     # Mobile-Agent-v3 适配器
│       └── call_mobile_agent_e.py   # 外部模型调用
│
├── 🌐 分布式训练 (推荐用于 8GB VRAM)
│   └── distributed/
│       ├── server.py          # 训练服务器 (运行在 24GB+ GPU)
│       ├── client.py          # 训练客户端 (运行在 8GB GPU + Android)
│       ├── start_server.py    # 快速启动服务器
│       ├── start_client.py    # 快速启动客户端
│       ├── test_server.py     # 测试服务器功能
│       ├── test_connection.py # 测试网络连通性
│       ├── README.md          # 完整使用指南
│       └── SETUP.md           # 快速设置指南
│
├── 📝 示例脚本
│   ├── example_local_model_training.py  # 本地单机训练 (需要 16GB+ VRAM)
│   ├── example_real_training.py         # 完整训练流程示例
│   ├── example_train.py                 # 基础训练示例
│   └── example_sequential_train.py      # 序列训练示例
│
├── 🧪 测试脚本
│   ├── test_pipeline.py          # 测试训练管道
│   ├── test_quantization.py      # 测试量化
│   ├── test_strict_format.py     # 测试格式检查
│   ├── test_invalid_early_stop.py # 测试 invalid 早停
│   ├── test_json_extraction.py   # 测试 JSON 提取
│   ├── test_improved_json.py     # 测试改进的 JSON 解析
│   └── test_screenshot.py        # 测试截图处理
│
├── 📚 文档
│   ├── README.md                    # 主文档
│   ├── FOLDER_STRUCTURE.md          # 本文件
│   ├── QUICKSTART.md                # 快速开始
│   ├── GETTING_STARTED.md           # 入门指南
│   ├── REAL_TRAINING_GUIDE.md       # 真实训练指南
│   ├── TRAINING_QUICKSTART.md       # 训练快速开始
│   ├── IMPLEMENTATION_SUMMARY.md    # 实现总结
│   ├── PROJECT_STRUCTURE.md         # 项目结构
│   ├── STRUCTURE_MIGRATION.md       # 结构迁移指南
│   ├── INTEGRATION_SUMMARY.md       # 集成总结
│   ├── INITIALIZATION_GUIDE.md      # 初始化指南
│   └── UPDATE_SUMMARY.md            # 更新总结
│
├── 🗂️ 运行时文件夹
│   └── logs/                  # 训练日志 (自动生成)
│
└── requirements.txt           # Python 依赖
```

## 🎯 快速导航

### 我该从哪里开始?

#### 场景 1: 我有 8GB VRAM GPU + Android 设备

**推荐**: 使用分布式训练

```bash
cd distributed
# 1. 先阅读快速设置
cat SETUP.md

# 2. 测试连接
python test_connection.py --server_ip <服务器IP> --port 8000

# 3. 启动客户端
python start_client.py
```

📖 **文档**: [`distributed/SETUP.md`](./distributed/SETUP.md)

---

#### 场景 2: 我有 16GB+ VRAM GPU

**推荐**: 本地单机训练

```bash
# 直接运行本地训练
python example_local_model_training.py
```

📖 **文档**: [`REAL_TRAINING_GUIDE.md`](./REAL_TRAINING_GUIDE.md)

---

#### 场景 3: 我想了解系统架构

**推荐**: 先阅读文档

1. [`README.md`](./README.md) - 系统概述
2. [`PROJECT_STRUCTURE.md`](./PROJECT_STRUCTURE.md) - 项目结构
3. [`IMPLEMENTATION_SUMMARY.md`](./IMPLEMENTATION_SUMMARY.md) - 实现细节

---

#### 场景 4: 我想快速测试

**推荐**: 运行测试脚本

```bash
# 测试格式检查
python test_strict_format.py

# 测试 invalid 早停
python test_invalid_early_stop.py

# 测试完整管道
python test_pipeline.py
```

## 📦 核心模块说明

### 1. Adapters (适配器)

**位置**: `adapters/`

**作用**: 连接模型和环境

| 文件 | 说明 |
|------|------|
| `local_model.py` | 本地模型包装器,支持 8bit 量化,提供统一接口 |
| `mobile_v3_adapter.py` | 核心适配器,处理动作执行、格式检查、奖励计算 |
| `call_mobile_agent_e.py` | 外部 API 模型调用 (如 Gemini) |

**关键功能**:
- ✅ 严格 JSON 格式检查
- ✅ Invalid 动作立即终止
- ✅ 统一奖励系统 (A: +1.0, B: -0.5, C: -0.1, invalid: -0.5)
- ✅ 截图保存和路径管理

---

### 2. Distributed Training (分布式训练)

**位置**: `distributed/`

**作用**: 解决小显存 GPU 无法训练的问题

**架构**:
```
┌──────────────────────┐         ┌──────────────────────┐
│ 客户端 (机器 A)       │         │ 服务器 (机器 B)       │
│                      │         │                      │
│ • 8GB VRAM          │  HTTP   │ • 24GB+ VRAM        │
│ • Android 设备      │ ─────>  │ • Flask 服务         │
│ • 推理模式          │  轨迹    │ • 梯度计算          │
│ • 收集数据          │         │ • 参数更新          │
│                      │         │ • 保存检查点        │
└──────────────────────┘         └──────────────────────┘
```

**核心文件**:

| 文件 | 说明 |
|------|------|
| `server.py` | Flask 服务器,负责模型加载、log_probs 计算、梯度更新 |
| `client.py` | 训练客户端,负责任务执行、轨迹收集、数据提交 |
| `start_server.py` | 服务器快速启动脚本 |
| `start_client.py` | 客户端快速启动脚本 |
| `test_server.py` | 测试服务器功能 |
| `test_connection.py` | 测试网络连通性 |

**API 端点**:
- `GET /health` - 健康检查
- `POST /submit_trajectory` - 提交轨迹
- `POST /update_model` - 触发模型更新
- `POST /save_model` - 保存模型
- `GET /stats` - 获取统计信息

📖 **详细文档**: [`distributed/README.md`](./distributed/README.md)

---

### 3. Training Core (训练核心)

**位置**: 根目录

**核心文件**:

| 文件 | 说明 |
|------|------|
| `config.py` | 训练配置类,定义所有超参数 |
| `student_population.py` | 数据结构 (TrajectoryStep, Trajectory, StudentModel) |
| `teacher.py` | 教师模型,用于生成奖励信号 |
| `trainer.py` | 训练器,实现 GRPO 算法 |
| `losses.py` | 损失函数 (REINFORCE, KD) |
| `knowledge_base.py` | 知识库,存储历史经验 |

---

### 4. Example Scripts (示例脚本)

**位置**: 根目录

| 文件 | 用途 | 硬件要求 |
|------|------|----------|
| `example_local_model_training.py` | 本地单机训练 | 16GB+ VRAM |
| `example_real_training.py` | 完整训练流程 | 16GB+ VRAM |
| `example_train.py` | 基础训练示例 | 8GB+ VRAM |
| `example_sequential_train.py` | 序列训练 | 8GB+ VRAM |

---

### 5. Test Scripts (测试脚本)

**位置**: 根目录

| 文件 | 测试内容 |
|------|----------|
| `test_pipeline.py` | 完整训练管道 |
| `test_quantization.py` | 8bit 量化功能 |
| `test_strict_format.py` | 格式检查 |
| `test_invalid_early_stop.py` | Invalid 早停机制 |
| `test_json_extraction.py` | JSON 提取 |
| `test_improved_json.py` | 改进的 JSON 解析 |
| `test_screenshot.py` | 截图处理 |

## 🔧 配置文件说明

### config.py

```python
@dataclass
class TrainingConfig:
    # 基础配置
    learning_rate: float = 5e-6
    num_epochs: int = 10
    gamma: float = 0.99  # 折扣因子
    
    # 任务配置
    max_steps_per_task: int = 15
    tasks_per_epoch: int = 5
    
    # 模型配置
    model_path: str = "./UI-TARS-2B-SFT"
    load_in_8bit: bool = True
    
    # 日志配置
    log_dir: str = "./logs"
    save_every: int = 1  # 每 N 个 epoch 保存一次
```

### start_server.py

```python
MODEL_PATH = r"C:\path\to\UI-TARS-2B-SFT"
PORT = 8000
DEVICE = "cuda"
```

### start_client.py

```python
SERVER_URL = "http://192.168.1.100:8000"
ADB_PATH = r"C:\platform-tools\adb.exe"
API_KEY = "your_api_key"
BASE_URL = "https://api.example.com"
```

## 📊 工作流程

### 分布式训练流程

```
1. [服务器] 启动 Flask 服务,加载模型
   ↓
2. [客户端] 连接服务器,测试健康状态
   ↓
3. [客户端] 执行任务,收集轨迹 (推理模式,不计算梯度)
   ↓
4. [客户端] 提交轨迹到服务器 (HTTP POST)
   ↓
5. [服务器] 接收轨迹,放入队列
   ↓
6. [客户端] 定期触发模型更新
   ↓
7. [服务器] 批量处理轨迹:
   - 重新推理获取 log_probs
   - 计算 REINFORCE 损失
   - 梯度下降更新参数
   ↓
8. [服务器] 保存模型检查点
   ↓
9. 重复 3-8
```

### 本地训练流程

```
1. 初始化模型 (LocalModelWrapper)
   ↓
2. 连接 Android 设备 (AndroidController)
   ↓
3. 创建适配器 (MobileV3Adapter)
   ↓
4. For each epoch:
   - For each task:
     * 执行任务,收集轨迹
     * 计算奖励
   - 计算损失
   - 梯度更新
   - 保存检查点
   ↓
5. 训练完成
```

## 🐛 故障排查

### 常见问题速查表

| 问题 | 解决方案 | 相关文件 |
|------|---------|---------|
| CUDA out of memory | 使用分布式训练或启用 8bit 量化 | `distributed/` |
| 连接服务器失败 | 运行 `test_connection.py` 诊断 | `distributed/test_connection.py` |
| 格式错误频繁 | 已实现严格检查 + 早停,查看日志 | `adapters/mobile_v3_adapter.py` |
| 模型不学习 | 检查奖励、学习率、梯度统计 | `example_local_model_training.py` |
| ADB 连接失败 | 检查设备连接:`adb devices` | - |

## 📖 文档阅读顺序

### 新手推荐路径

1. ✅ **[FOLDER_STRUCTURE.md](./FOLDER_STRUCTURE.md)** ← 你在这里
2. **[QUICKSTART.md](./QUICKSTART.md)** - 5 分钟快速开始
3. **[distributed/SETUP.md](./distributed/SETUP.md)** - 分布式训练设置
4. **[GETTING_STARTED.md](./GETTING_STARTED.md)** - 详细入门

### 进阶开发路径

1. **[README.md](./README.md)** - 系统概述
2. **[PROJECT_STRUCTURE.md](./PROJECT_STRUCTURE.md)** - 项目结构
3. **[IMPLEMENTATION_SUMMARY.md](./IMPLEMENTATION_SUMMARY.md)** - 实现细节
4. **[distributed/README.md](./distributed/README.md)** - 分布式训练完整文档

## 🎓 学习资源

### 示例代码

- **最简单**: `example_train.py`
- **推荐学习**: `example_local_model_training.py`
- **生产环境**: `distributed/client.py` + `distributed/server.py`

### 测试用例

- **单元测试**: `test_*.py` 文件
- **集成测试**: `test_pipeline.py`
- **网络测试**: `distributed/test_connection.py`

---

**选择适合你的路径,开始训练!** 🚀

- 💡 **新手**: → [`QUICKSTART.md`](./QUICKSTART.md)
- 💻 **8GB VRAM**: → [`distributed/SETUP.md`](./distributed/SETUP.md)
- 🖥️ **16GB+ VRAM**: → [`REAL_TRAINING_GUIDE.md`](./REAL_TRAINING_GUIDE.md)
- 🔬 **开发者**: → [`README.md`](./README.md)
