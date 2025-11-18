# 使用真实 Mobile-Agent-v3 进行训练指南

## 🎯 概述

本指南说明如何将 `mobile_v3/run_mobileagentv3.py` 的实际执行流程集成到训练系统中，使用 Android Studio 模拟器进行真实训练。

---

## 📐 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      Training System                            │
│                    (training/ 目录)                             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ UnifiedTrainer                                            │  │
│  │  - GRPO Loss                                             │  │
│  │  - KD Loss                                               │  │
│  │  - Knowledge Base                                        │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│               MobileV3Adapter                                   │
│             (training/adapters/)                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 适配层：连接训练系统和 Mobile-Agent-v3                     │  │
│  │  - 包装 mobile_v3 的执行流程                              │  │
│  │  - 提供标准的训练接口                                      │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│             Mobile-Agent-v3 Components                          │
│             (mobile_v3/ 目录)                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ Manager (规划)    ← 调用 vLLM API                         │  │
│  │ Executor (执行)   ← 调用 vLLM API                         │  │
│  │ Reflector (反思)  ← 调用 vLLM API                         │  │
│  │ Notetaker (记录)  ← 调用 vLLM API                         │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│              AndroidController                                  │
│            (mobile_v3/utils/)                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 通过 ADB 控制 Android 设备                                 │  │
│  │  - 截图                                                    │  │
│  │  - 点击、滑动、输入                                         │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
              Android Studio
                Emulator
```

---

## 🔧 关键文件说明

### 1. `training/adapters/mobile_v3_adapter.py`

**作用**：适配器，连接训练系统和 Mobile-Agent-v3

**主要功能**：
- `reset(instruction)`: 重置环境，开始新任务
- `step(instruction, state)`: 执行一步完整的 Mobile-Agent-v3 流程
  - Manager: 规划下一步
  - Executor: 执行动作
  - Reflector: 反思结果
  - Notetaker: 记录重要信息（可选）

**关键特性**：
```python
result = adapter.step(instruction, state)
# result 包含:
# - action: 执行的动作
# - observation: 观察结果
# - done: 是否完成
# - success: 是否成功
# - manager_output: Manager 的输出
# - executor_output: Executor 的输出
# - reflector_output: Reflector 的输出
```

### 2. `training/example_real_training.py`

**作用**：完整的训练示例

**展示内容**：
- 如何连接 Android Studio 模拟器
- 如何使用 `MobileV3Adapter`
- 如何进行数据收集
- 简化的训练循环

---

## 🚀 快速开始

### 步骤 1: 准备环境

#### 1.1 启动 Android Studio 模拟器

```bash
# 查看可用的模拟器
emulator -list-avds

# 启动模拟器
emulator -avd <AVD_NAME> -no-snapshot
```

#### 1.2 启动 vLLM 服务

```bash
# 启动 vLLM 服务（根据您的模型路径调整）
python -m vllm.entrypoints.openai.api_server \
    --model C:\Users\zhouyx\Desktop\MobileAgent-1\Mobile-Agent-v3\UI-TARS-2B-SFT \
    --trust-remote-code \
    --port 8000
```

#### 1.3 确认 ADB 连接

```bash
# 检查设备连接
adb devices
# 应该看到模拟器设备
```

### 步骤 2: 配置训练参数

编辑 `training/example_real_training.py`:

```python
# ADB 路径
ADB_PATH = r"C:\Users\zhouyx\AppData\Local\Android\Sdk\platform-tools\adb.exe"

# vLLM API 配置
API_KEY = "your-api-key"
BASE_URL = "http://localhost:8000/v1"
MODEL_NAME = "ByteDance-Seed/UI-TARS-2B-SFT"

# OpenAI API（用于教师模型）
# 如果不想使用 OpenAI，可以设置 teacher_model=None 使用启发式评估
teacher_api_key = 'your-openai-api-key'
```

### 步骤 3: 运行训练

```bash
cd training
python example_real_training.py
```

---

## 📊 执行流程详解

### 单步执行流程

当调用 `adapter.step(instruction, state)` 时，会执行以下流程：

```
1. Manager (规划阶段)
   ├─> 输入: 任务指令 + 当前截图 + 历史信息
   ├─> 调用: vLLM API
   ├─> 输出: 规划和下一步子目标
   └─> 保存: logs/step_N/manager.json

2. Executor (执行阶段)
   ├─> 输入: 子目标 + 当前截图
   ├─> 调用: vLLM API
   ├─> 输出: 具体动作 (click/swipe/type/...)
   ├─> 执行: 通过 ADB 控制设备
   └─> 保存: logs/step_N/operator.json

3. 等待动作完成
   └─> sleep(2-8秒)

4. 获取新截图
   └─> 通过 ADB 截取当前屏幕

5. Reflector (反思阶段)
   ├─> 输入: 动作前截图 + 动作后截图
   ├─> 调用: vLLM API
   ├─> 输出: 动作结果评估 (A/B/C)
   │   - A: 成功
   │   - B: 失败，进入错误页面
   │   - C: 失败，没有变化
   └─> 保存: logs/step_N/reflector.json

6. Notetaker (可选记录阶段)
   ├─> 输入: 当前截图
   ├─> 调用: vLLM API
   ├─> 输出: 重要信息记录
   └─> 保存: logs/step_N/notekeeper.json
```

### 训练流程

```
For each epoch:
    For each task:
        1. 重置环境: env.reset(task)
        
        2. For each step (max 15 steps):
            a. 执行 Mobile-Agent-v3: result = adapter.step(task)
            b. 收集轨迹数据:
               - states
               - actions
               - observations
               - outcomes (A/B/C)
            c. 检查是否完成: if result['done']: break
        
        3. 教师评估:
           - TeacherReflector: 生成奖励向量
           - TeacherCurator: 提炼黄金见解
        
        4. 更新知识库:
           - 存储高质量的执行片段
        
        5. 计算损失:
           - L_GRPO: 基于奖励的对比学习
           - L_KD: 知识蒸馏
           - L_total = L_GRPO + λ·L_KD
        
        6. 梯度更新:
           - 反向传播
           - 更新模型参数
```

---

## ⚙️ 重要配置说明

### 1. 执行模式

```python
# 串行模式（推荐：显存有限）
execution_mode='sequential'
sequential_config={
    'clear_cache_after_each': True,
    'unload_model_after_each': False,  # API 模式不需要卸载
    'show_progress': True,
}

# 并行模式（推荐：显存充足）
execution_mode='parallel'
```

### 2. 学生模型配置

**方案 A: 使用 vLLM API（推荐）**

```python
model_config={
    'type': 'mobile_agent_v3',
    'api_key': 'your-api-key',
    'base_url': 'http://localhost:8000/v1',
    'model_name': 'ByteDance-Seed/UI-TARS-2B-SFT',
}
```

**优点**：
- ✅ 无显存限制
- ✅ 稳定高效
- ✅ 支持多学生并行

**方案 B: 本地加载模型（高级）**

```python
model_config={
    'type': 'local',
    'model_name': 'ByteDance-Seed/UI-TARS-2B-SFT',
    'model_path': '/path/to/model',
    'load_in_8bit': True,
    'torch_dtype': 'float16',
}
```

**优点**：
- ✅ 可以进行梯度更新
- ✅ 完整的端到端训练

**缺点**：
- ❌ 显存占用大
- ❌ 需要实现更多集成代码

### 3. 教师模型配置

**方案 A: 使用 GPT-4（推荐）**

```python
teacher_model='gpt-4'
api_key='your-openai-api-key'
```

**方案 B: 使用本地模型**

```python
teacher_model='local'
teacher_model_path='/path/to/teacher/model'
```

**方案 C: 使用启发式评估（无需 API）**

```python
teacher_model=None  # 使用内置的启发式评估
```

---

## 🔍 调试和监控

### 查看执行日志

训练过程中的所有执行日志会保存在：

```
./logs/training/
├── YYYYMMDD_HHMMSS_task_name/
│   ├── images/
│   │   ├── screenshot_*.png
│   ├── step_1/
│   │   ├── manager.json
│   │   ├── operator.json
│   │   ├── reflector.json
│   │   └── notekeeper.json (可选)
│   ├── step_2/
│   └── ...
```

### 实时监控

```python
# 在 adapter.step() 中已经有详细的打印输出
# 您可以看到:
# - Manager 的规划
# - Executor 的动作
# - Reflector 的评估结果
```

### TensorBoard 监控

```bash
tensorboard --logdir=./logs
```

---

## 🐛 常见问题

### Q1: 模拟器连接不上

```bash
# 1. 检查设备
adb devices

# 2. 重启 ADB 服务
adb kill-server
adb start-server

# 3. 确认端口
adb connect localhost:5555
```

### Q2: vLLM API 调用失败

```python
# 检查 vLLM 服务是否运行
curl http://localhost:8000/v1/models

# 查看 vLLM 日志
# 确认模型路径和配置正确
```

### Q3: 截图失败

```python
# 检查 ADB 路径
print(controller.adb_path)

# 手动测试截图
adb shell screencap /sdcard/test.png
adb pull /sdcard/test.png
```

### Q4: 动作执行没反应

```python
# 增加等待时间
time.sleep(5)  # 在动作执行后等待更长时间

# 检查坐标是否正确
# 使用 abs 坐标模式
coor_type="abs"
```

### Q5: 训练太慢

**原因**：每一步都需要调用 vLLM API 4次（Manager, Executor, Reflector, Notetaker）

**优化方案**：
1. 关闭 Notetaker：`if_notetaker=False`
2. 减少最大步数：`max_steps=10`
3. 使用更快的模型：如 2B 而非 7B
4. 批量处理：收集多个轨迹后再训练

---

## 📈 训练效果评估

### 1. 任务成功率

```python
# 计算每个任务的成功率
success_rate = num_success / num_total_tasks
```

### 2. 平均步数

```python
# 成功任务的平均步数
avg_steps = sum(steps_per_task) / num_success
```

### 3. 动作准确率

```python
# Reflector 评估为 A 的比例
action_accuracy = num_outcome_A / num_total_actions
```

---

## 🎯 下一步

1. **完整集成 UnifiedTrainer**
   - 目前 `example_real_training.py` 是简化版本
   - 需要完整实现 GRPO 和 KD 损失

2. **实现本地模型训练**
   - 将 vLLM API 替换为本地模型
   - 支持梯度反传

3. **优化训练效率**
   - 批量处理轨迹
   - 异步执行
   - 缓存机制

4. **扩展任务池**
   - 添加更多真实任务
   - 任务难度分级
   - 增量学习

---

## 📚 相关文档

- [快速开始](GETTING_STARTED.md)
- [初始化指南](INITIALIZATION_GUIDE.md)
- [配置示例](configs_examples.py)
- [项目结构](PROJECT_STRUCTURE.md)

---

## ✅ 检查清单

在开始真实训练前，请确认：

- [ ] Android Studio 模拟器已启动
- [ ] ADB 连接正常（`adb devices`）
- [ ] vLLM 服务已启动并可访问
- [ ] API 密钥已正确配置
- [ ] 训练代码中的路径已修改为您的实际路径
- [ ] 磁盘空间充足（日志会占用较多空间）
- [ ] 网络稳定（如果使用 OpenAI API）

---

祝训练顺利！🚀

如有问题，请参考上述调试部分或提交 Issue。

