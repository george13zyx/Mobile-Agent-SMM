# Mobile-Agent-v3 分布式训练架构说明

## 🎯 正确的架构设计 (服务器统一推理和训练)

### 完整的实时更新架构

```
┌─────────────────────────────────────────────────────────────────┐
│                  客户端 (机器 A - 无需 GPU!)                     │
│                                                                  │
│  ┌────────────────────────────────────────────────────────┐    │
│  │  Android Controller                                     │    │
│  │  - 连接 Android 设备                                    │    │
│  │  - 执行动作指令                                         │    │
│  │  - 获取截图和结果                                       │    │
│  └────────────────────────────────────────────────────────┘    │
│           ↓ 上传截图                                            │
│           ↑ 接收动作                                            │
│  ┌────────────────────────────────────────────────────────┐    │
│  │  教师模型 API (Gemini / GPT-4)                          │    │
│  │  - 评估执行结果                                         │    │
│  │  - 给出奖励信号 (A/B/C)                                 │    │
│  └────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
           ↓ HTTP 请求 (截图 + 任务)
           ↓ HTTP 响应 (动作指令)
┌─────────────────────────────────────────────────────────────────┐
│                    服务器 (机器 B - 24GB GPU)                    │
│                                                                  │
│  ┌────────────────────────────────────────────────────────┐    │
│  │  推理服务 (实时响应)                                    │    │
│  │  ┌──────────────────────────────────────────────┐      │    │
│  │  │  UI-TARS-2B-SFT (最新版本)                   │      │    │
│  │  │  - Manager: 规划任务                         │      │    │
│  │  │  - Executor: 生成动作                        │      │    │
│  │  │  - Reflector: 反思结果                       │      │    │
│  │  │  - 实时推理,立即返回动作                     │      │    │
│  │  └──────────────────────────────────────────────┘      │    │
│  └────────────────────────────────────────────────────────┘    │
│           ↓ 记录轨迹到队列                                      │
│  ┌────────────────────────────────────────────────────────┐    │
│  │  训练服务 (后台异步)                                    │    │
│  │  ┌──────────────────────────────────────────────┐      │    │
│  │  │  UI-TARS-2B-SFT (同一个模型)                 │      │    │
│  │  │  1. 从队列获取轨迹                           │      │    │
│  │  │  2. 重新推理计算 log_probs                   │      │    │
│  │  │  3. 计算损失                                 │      │    │
│  │  │  4. 梯度更新参数                             │      │    │
│  │  │  5. 推理服务自动使用最新参数                 │      │    │
│  │  └──────────────────────────────────────────────┘      │    │
│  └────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

### 🌟 核心优势

1. **实时更新**: 推理和训练共享同一个模型,训练更新后立即生效
2. **轻量客户端**: 客户端不需要 GPU,只负责 Android 控制
3. **统一管理**: 所有模型逻辑在服务器端,便于维护
4. **在线学习**: 边执行边训练,模型持续改进

---

## 📊 角色对比

| 组件 | 模型 | 位置 | 作用 | 是否需要 API |
|------|------|------|------|-------------|
| **Android Controller** | - | 客户端 | 执行动作,获取截图 | ❌ |
| **教师模型** | Gemini/GPT-4 | 客户端调用 API | 评估&奖励 | ✅ 需要 |
| **Manager** | UI-TARS-2B-SFT | 服务器 | 任务规划 | ❌ |
| **Executor** | UI-TARS-2B-SFT | 服务器 | 生成动作 | ❌ |
| **Action Reflector** | UI-TARS-2B-SFT | 服务器 | 反思结果 | ❌ |
| **训练器** | UI-TARS-2B-SFT | 服务器 (同一模型) | 梯度更新 | ❌ |

---

## 🔄 完整工作流程

### 步骤 1: 客户端初始化
```python
# 客户端只需要:
# 1. Android Controller
android_controller = AndroidController(adb_path)

# 2. 教师模型 API
teacher_api = GeminiAPI(api_key, base_url)

# 3. 服务器连接
server_url = "http://192.168.1.100:8000"
```

### 步骤 2: 执行任务 (客户端 ↔ 服务器实时交互)
```python
for step in range(max_steps):
    # 1. 获取当前截图
    screenshot = android_controller.get_screenshot()
    
    # 2. 发送到服务器,获取动作 (实时推理)
    response = requests.post(f"{server_url}/get_action", json={
        'task': task,
        'screenshot': base64_encode(screenshot),
        'history': history
    })
    # 服务器端 UI-TARS-2B-SFT (最新版本):
    #   - Manager 规划
    #   - Executor 生成动作
    #   - Reflector 反思
    #   - 返回动作指令
    
    action = response.json()['action']
    
    # 3. 客户端执行动作
    result = android_controller.execute(action)
    
    # 4. 客户端调用教师模型评估
    evaluation = teacher_api.evaluate(
        task=task,
        action=action,
        result=result,
        screenshot=screenshot
    )
    # 返回: {"outcome": "A", "reward": 1.0}
    
    # 5. 发送评估结果到服务器 (记录轨迹)
    requests.post(f"{server_url}/record_step", json={
        'task': task,
        'screenshot': base64_encode(screenshot),
        'action': action,
        'reward': evaluation['reward'],
        'outcome': evaluation['outcome']
    })
    # 服务器端会将这一步加入训练队列
```

### 步骤 3: 服务器后台训练 (异步进行)
```python
# 服务器后台训练线程
while True:
    # 1. 从队列获取轨迹
    if training_queue.qsize() >= batch_size:
        trajectories = get_batch_from_queue()
        
        # 2. 使用相同的 UI-TARS-2B-SFT 重新推理
        for trajectory in trajectories:
            for step in trajectory:
                # 重新推理,计算 log_probs
                result = model.inference(
                    step['screenshot'],
                    task,
                    return_log_probs=True
                )
                loss += -result['log_prob'] * step['reward']
        
        # 3. 梯度更新 (in-place 更新模型参数)
        loss.backward()
        optimizer.step()
        
        # 4. 下一次推理服务调用时,自动使用更新后的参数!
```

### 步骤 4: 实时更新验证
```python
# 客户端继续执行任务时,会自动使用服务器最新的模型
# 因为推理和训练共享同一个模型实例

# 第 1 个任务: 使用初始模型
# 训练更新...
# 第 2 个任务: 使用更新后的模型
# 训练更新...
# 第 3 个任务: 使用再次更新的模型
# ...持续改进
```

---

## ⚙️ 配置说明

### 客户端配置 (start_client.py)

```python
# 服务器地址
SERVER_URL = "http://192.168.1.100:8000"

# Android 配置
ADB_PATH = r"C:\platform-tools\adb.exe"

# 教师模型 (Gemini API - 用于评估)
TEACHER_API_KEY = "AIzaSyXXXXXXXXXXXXXXXXXXXXXXXX"
TEACHER_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TEACHER_MODEL = "gemini-2.0-flash-exp"

# 客户端不需要配置学生模型!全在服务器上
```

### 服务器配置 (start_server.py)

```python
# 学生模型 (UI-TARS-2B-SFT)
MODEL_PATH = r"C:\path\to\UI-TARS-2B-SFT"
PORT = 8000
DEVICE = "cuda"
LOAD_IN_8BIT = True

# 推理和训练共享同一个模型实例
```

### 为什么要这样设计？

#### 1. 客户端无需 GPU (轻量化)
- **只负责**: Android 控制 + 教师评估
- **无需显存**: 可以在任何机器上运行
- **网络通信**: 截图上传,动作下载 (~1MB/次)
- **低延迟**: 局域网延迟 10-50ms 可接受

#### 2. 服务器统一管理 (实时更新)
- **推理服务**: 实时响应客户端请求
- **训练服务**: 后台异步更新参数
- **共享模型**: 推理和训练使用同一个模型实例
- **立即生效**: 训练更新后,下一次推理自动使用新参数

#### 3. 教师模型用 API (高质量评估)
- **强大能力**: Gemini/GPT-4 理解能力更强
- **准确评估**: 给出准确的奖励信号
- **客户端调用**: 不占用服务器显存

#### 4. 在线学习循环
```
推理 → 执行 → 评估 → 训练 → 更新 → 推理(新) → ...
  ↑______________________________________________|
           持续改进,实时更新
```

---

## 🆚 对比之前的错误设计

### ❌ 错误设计 (之前)
```python
客户端: Gemini API → 生成动作
            ↓
服务器: UI-TARS-2B-SFT → 重新推理轨迹

问题:
1. Gemini 和 UI-TARS 生成的动作可能不同
2. 训练数据和推理来源不一致
3. 学生模型学不到 Manager/Reflector 的能力
```

### ✅ 正确设计 (现在)
```python
客户端: UI-TARS-2B-SFT → 生成动作
        教师模型 (Gemini) → 评估&奖励
            ↓
服务器: UI-TARS-2B-SFT → 重新推理轨迹 + 优化

优势:
1. 同一个模型的推理和训练,一致性强
2. 教师模型专注评估,学生模型专注执行
3. 学生模型学习完整的 Manager+Executor+Reflector
```

---

## 💡 显存使用对比

### 客户端 (无需 GPU!)
```
Android Controller:                   ~100 MB RAM
教师 API (远程):                       0 显存
网络通信缓冲:                          ~50 MB RAM
总计:                                 ~150 MB RAM ✅ 笔记本都可以
```

### 服务器 (24GB GPU)
```
UI-TARS-2B-SFT (推理+训练, 8bit):     ~3 GB
梯度和优化器状态:                      ~5 GB
推理缓冲:                              ~2 GB
训练批处理缓冲:                        ~2 GB
剩余:                                 ~12 GB ✅ 充足

优势: 推理和训练共享模型权重,节省显存!
```

---

## 🚀 如何使用正确的架构

### 1. 服务器配置和启动 (机器 B)
```bash
cd training/distributed

# 编辑 start_server.py
# MODEL_PATH = r"D:\Models\UI-TARS-2B-SFT"

# 启动服务器 (推理+训练一体)
python start_server.py
```

**服务器会启动两个服务**:
- 推理服务: 实时响应客户端请求 (`/get_action`)
- 训练服务: 后台异步训练 (共享同一模型)

### 2. 客户端配置和启动 (机器 A)
```bash
cd training/distributed

# 编辑 start_client.py
# SERVER_URL = "http://192.168.1.100:8000"
# ADB_PATH = r"C:\platform-tools\adb.exe"
# TEACHER_API_KEY = "AIzaSy..."

# 启动客户端 (无需 GPU)
python start_client.py
```

**客户端只需要**:
- Android 设备连接
- 教师模型 API key
- 服务器网络连接

### 3. 观察实时更新训练
```bash
# 客户端日志:
Task: Open YouTube
  Step 1:
    → 发送截图到服务器
    ← 收到动作: tap(540, 960)
    → 执行动作: 成功
    → 教师评估: A (reward: +1.0)
    → 记录到服务器

  Step 2:
    → 发送截图到服务器 (使用更新后的模型!)
    ← 收到动作: input("AI tutorials")
    ...

# 服务器日志:
[推理] 客户端请求动作 → Manager 规划 → Executor 生成 → 返回
[训练] 队列大小: 3 → 开始训练
[训练] 轨迹 1: 重新推理 → 计算损失 0.234
[训练] 梯度更新 → 完成
[推理] 客户端请求动作 → 使用更新后的模型 → 返回
```

### 4. 实时效果验证
```python
# 任务 1 (使用初始模型)
→ 推理: 生成动作
→ 评估: 奖励 -0.1
→ 训练: 更新参数

# 任务 2 (使用更新后的模型)
→ 推理: 生成更好的动作 (已学习)
→ 评估: 奖励 +1.0
→ 训练: 继续更新

# 模型持续改进...
```

---

## 📖 相关代码位置

- **客户端适配器**: `training/adapters/mobile_v3_adapter.py`
- **学生模型包装器**: `training/adapters/local_model.py`
- **教师模型 API**: `training/adapters/call_mobile_agent_e.py`
- **服务器训练**: `training/distributed/server.py`
- **客户端执行**: `training/distributed/client.py`

---

## ⚠️ 注意事项

1. **网络延迟**:
   - 每步需要上传截图 (~500KB) 和下载动作 (~1KB)
   - 局域网延迟 10-50ms 可接受
   - 建议客户端和服务器在同一网络

2. **教师模型 API 费用**:
   - Gemini: 免费额度足够测试
   - GPT-4 Vision: 按使用计费
   - 客户端调用,不占服务器资源

3. **实时更新的权衡**:
   - ✅ 优势: 模型立即更新,无需同步
   - ⚠️ 注意: 训练时会略微影响推理速度
   - 💡 解决: 设置训练批次间隔,避免频繁更新

4. **并发控制**:
   - 推理和训练可能同时访问模型
   - 需要使用线程锁保证安全
   - 建议: 推理优先,训练在空闲时进行

5. **模型检查点**:
   - 定期保存服务器模型
   - 客户端自动使用最新版本,无需下载

---

## 🔌 服务器 API 端点设计

### 推理服务端点

#### 1. POST `/get_action` - 获取动作 (实时推理)
```python
Request:
{
    "task": "Open YouTube",
    "screenshot": "base64_encoded_image",
    "history": [
        {"action": "tap", "result": "success"},
        ...
    ]
}

Response:
{
    "action": {
        "action": "tap",
        "coordinate": [540, 960],
        "thought": "Need to tap YouTube icon"
    },
    "success": true
}
```

#### 2. POST `/record_step` - 记录步骤到训练队列
```python
Request:
{
    "task": "Open YouTube",
    "screenshot": "base64_encoded_image",
    "action": {"action": "tap", "coordinate": [540, 960]},
    "reward": 1.0,
    "outcome": "A"
}

Response:
{
    "success": true,
    "queue_size": 15,
    "message": "Step recorded for training"
}
```

### 训练服务端点 (已有)

#### 3. POST `/update_model` - 触发训练
自动从队列取数据训练

#### 4. GET `/stats` - 获取统计
```json
{
    "model_version": 123,
    "total_updates": 45,
    "queue_size": 8,
    "last_loss": 0.234
}
```

---

## 🎯 实现优先级

### 阶段 1: 核心功能 (必须)
- [x] 服务器模型加载
- [ ] `/get_action` 端点实现
- [ ] `/record_step` 端点实现
- [ ] 后台训练线程
- [ ] 客户端修改为远程调用

### 阶段 2: 优化 (推荐)
- [ ] 推理缓存 (相同截图复用)
- [ ] 批量推理 (多客户端)
- [ ] 训练优先级控制
- [ ] 模型版本管理

### 阶段 3: 高级 (可选)
- [ ] 模型 A/B 测试
- [ ] 分布式训练 (多 GPU)
- [ ] 推理加速 (TensorRT)
- [ ] 自动调参

---

**这才是真正实时更新的 Mobile-Agent-v3 分布式训练架构!** ✅
