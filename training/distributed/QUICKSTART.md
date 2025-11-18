# 快速启动指南

## 架构概述

```
服务器 (GPU 机器)              客户端 (Android 设备)
┌─────────────────────┐        ┌──────────────────┐
│  UI-TARS-2B-SFT     │        │  无需 GPU!       │
│                     │◄───────┤  Android 控制器  │
│  /get_action        │  推理  │  Teacher API     │
│  /record_step       │  请求  │  (Gemini)        │
│                     ├───────►│                  │
│  后台训练线程        │  返回  │  1. 截图         │
│  (自动更新参数)      │  动作  │  2. 发送到服务器 │
│                     │        │  3. 执行动作     │
│  实时更新 ✨         │        │  4. 评估结果     │
└─────────────────────┘        └──────────────────┘
```

**核心创新**: 
- 推理和训练共享同一个模型实例
- 训练原地更新参数 → 下一次推理立即生效
- 无需模型同步,无需客户端 GPU

## 第一步: 准备环境

### 服务器端 (GPU 机器)

1. **安装依赖**
```bash
cd training/distributed
pip install -r requirements.txt
```

2. **确认 GPU 可用**
```bash
python -c "import torch; print(torch.cuda.is_available())"
# 应该输出: True
```

3. **确认模型存在**
```bash
ls ../../UI-TARS-2B-SFT/
# 应该看到: config.json, model.safetensors, etc.
```

### 客户端 (Android 设备机器)

1. **安装 ADB**
```bash
# Windows: 下载 platform-tools
# Mac: brew install android-platform-tools
# Linux: sudo apt install adb
```

2. **连接 Android 设备**
```bash
adb devices
# 应该看到设备列表
```

3. **获取 Gemini API Key**
- 访问: https://ai.google.dev/
- 创建 API Key
- 记下 Key (稍后配置)

## 第二步: 配置

### 服务器配置 (start_server.py)

编辑 `training/distributed/start_server.py`:

```python
MODEL_PATH = r"C:\...\UI-TARS-2B-SFT"  # 修改为你的路径
PORT = 8000
HOST = "0.0.0.0"  # 允许外部访问
DEVICE = "cuda"
LOAD_IN_8BIT = True
BATCH_SIZE = 8        # 训练批次大小
UPDATE_INTERVAL = 60  # 检查间隔 (秒)
```

### 客户端配置 (start_client.py)

编辑 `training/distributed/start_client.py`:

```python
SERVER_URL = "http://192.168.1.100:8000"  # 修改为服务器 IP
ADB_PATH = r"C:\platform-tools\adb.exe"   # 修改为 ADB 路径
TEACHER_API_KEY = "your_gemini_key_here"  # 填入 Gemini Key
TEACHER_MODEL = "gemini-2.0-flash-exp"
MAX_EPOCHS = 5
TASKS_PER_EPOCH = 3
```

## 第三步: 启动服务器

### 方法 1: 使用启动脚本 (推荐)
```bash
cd training/distributed
python start_server.py
```

### 方法 2: 手动启动
```bash
python server.py \
    --model_path ../../UI-TARS-2B-SFT \
    --port 8000 \
    --host 0.0.0.0 \
    --device cuda \
    --load_in_8bit True \
    --batch_size 8 \
    --update_interval 60
```

**预期输出**:
```
🚀 加载模型: ../../UI-TARS-2B-SFT
   使用设备: cuda
   8bit 量化: True
✓ 模型加载完成

🔄 后台训练线程已启动
   批次大小: 8
   更新间隔: 60 秒

🚀 训练服务器启动在 http://0.0.0.0:8000
   健康检查: http://0.0.0.0:8000/health
   实时推理: http://0.0.0.0:8000/get_action
   记录步骤: http://0.0.0.0:8000/record_step
   训练统计: http://0.0.0.0:8000/stats
```

### 验证服务器

在**另一个终端**或浏览器中测试:

```bash
# 健康检查
curl http://localhost:8000/health

# 预期输出:
# {
#   "status": "healthy",
#   "gpu_info": "NVIDIA GeForce RTX 3090",
#   "model_loaded": true,
#   "training_stats": {...}
# }
```

## 第四步: 启动客户端

**重要**: 确保 Android 设备已连接并解锁!

### 方法 1: 使用启动脚本 (推荐)
```bash
cd training/distributed
python start_client.py
```

### 方法 2: 手动启动
```bash
python client_remote.py \
    --server_url http://192.168.1.100:8000 \
    --adb_path /path/to/adb \
    --teacher_api_key YOUR_GEMINI_KEY \
    --teacher_base_url https://generativelanguage.googleapis.com/v1beta \
    --teacher_model gemini-2.0-flash-exp \
    --max_epochs 5 \
    --tasks_per_epoch 3
```

**预期输出**:
```
======================================================================
Mobile-Agent-v3 远程推理训练客户端
======================================================================

🚀 远程推理客户端初始化
   服务器: http://192.168.1.100:8000
   Teacher 模型: gemini-2.0-flash-exp

✓ 服务器连接成功!
  状态: healthy
  GPU: NVIDIA GeForce RTX 3090
  模型加载: True
✓ Android 控制器初始化完成

📚 任务池: 5 个任务
🔄 实时更新: 每个步骤后自动更新模型

======================================================================
Epoch 1/5
======================================================================

======================================================================
执行任务: Open YouTube and search for 'AI tutorials'
======================================================================

  Step 1:
    截图大小: 487.3 KB
    调用服务器推理...
    动作: tap
    思考: I need to open the YouTube app...
    评估: B → 奖励: 0.5
    ✓ 步骤已记录 (队列: 1)

  Step 2:
    ...
```

## 第五步: 监控训练

### 实时监控

在新终端中:

```bash
# 每 10 秒查看统计
watch -n 10 'curl -s http://localhost:8000/stats | python -m json.tool'
```

### 手动查询

```bash
# 查看统计
curl http://localhost:8000/stats

# 预期输出:
# {
#   "training_stats": {
#     "total_updates": 15,
#     "current_loss": 0.234,
#     "last_update_time": "2025-01-15T10:30:45"
#   },
#   "queue_size": 3,
#   "gpu_info": "..."
# }
```

### 客户端日志

客户端会实时显示:
- 每个步骤的动作
- Teacher 评估结果
- 奖励值
- 服务器队列大小
- 训练更新次数

## 训练流程

```
客户端执行一个步骤:
  1. 获取截图 (PIL Image)
     ↓
  2. 转换为 base64
     ↓
  3. POST /get_action → 服务器推理
     ↓
  4. 获取 action
     ↓
  5. 执行动作 (tap/swipe/text)
     ↓
  6. 等待 2 秒
     ↓
  7. Teacher 评估 → reward
     ↓
  8. POST /record_step → 加入训练队列
     ↓
  9. 继续下一步...

服务器后台线程 (每 60 秒):
  1. 检查队列大小 >= 8?
     ↓
  2. 取出 8 个样本
     ↓
  3. 重新推理获取 log_prob
     ↓
  4. 计算 REINFORCE 损失: -log_prob * reward
     ↓
  5. backward() + optimizer.step()
     ↓
  6. 模型参数更新完成! ✨
     ↓
  7. 下一次 /get_action 立即使用新参数
```

## 常见问题

### Q1: 客户端无法连接服务器

**检查**:
```bash
# 确认服务器运行
curl http://server_ip:8000/health

# 检查防火墙
# Windows: 允许端口 8000
# Linux: sudo ufw allow 8000
```

### Q2: ADB 找不到设备

**解决**:
```bash
# 检查连接
adb devices

# 重启 ADB 服务
adb kill-server
adb start-server

# 确认设备已解锁且允许 USB 调试
```

### Q3: 推理速度慢

**优化**:
- 使用 8bit 量化: `--load_in_8bit True`
- 减少图像大小 (在客户端 resize)
- 使用更快的网络连接
- 考虑批量推理 (修改代码)

### Q4: 训练不触发

**检查**:
```bash
# 查看队列大小
curl http://server_ip:8000/stats

# 如果队列 < batch_size (8), 继续执行任务
# 或手动触发:
curl -X POST http://server_ip:8000/update_model
```

### Q5: GPU 内存不足

**解决**:
- 使用 8bit 量化: `--load_in_8bit True`
- 减少 batch_size: `--batch_size 4`
- 清理其他 GPU 进程
- 使用更小的模型

## 高级使用

### 保存训练后的模型

```bash
curl -X POST http://server_ip:8000/save_model \
    -H "Content-Type: application/json" \
    -d '{"save_path": "/path/to/save"}'
```

### 自定义任务池

编辑 `client_remote.py` 的 `task_pool`:

```python
task_pool = [
    "你的自定义任务 1",
    "你的自定义任务 2",
    "你的自定义任务 3",
]
```

### 调整训练参数

```bash
python server.py \
    --batch_size 16 \      # 更大的批次
    --update_interval 30   # 更频繁的检查
```

### 多客户端并行

可以同时运行多个客户端连接同一个服务器:

```bash
# 客户端 1 (设备 1)
python client_remote.py --server_url http://server:8000 ...

# 客户端 2 (设备 2)
python client_remote.py --server_url http://server:8000 ...
```

## 性能指标

### 预期延迟
- **单次推理**: 2-5 秒
- **单步执行**: 5-10 秒 (包括动作执行 + 评估)
- **批次训练**: 10-30 秒 (8 个样本)

### 资源占用
- **服务器 GPU**: ~12GB (UI-TARS-2B-SFT 8bit)
- **服务器 内存**: ~8GB
- **客户端 内存**: ~2GB (无需 GPU!)
- **网络带宽**: ~50KB/请求

### 训练效率
- **触发频率**: 队列 >= 8 或每 60 秒
- **每批样本**: 8 个步骤
- **更新生效**: 立即 (无延迟)

## 下一步

1. **实现真实的 Teacher API**
   - 修改 `client_remote.py` 的 `call_teacher_evaluation()`
   - 集成 Gemini API 调用
   - 参考 `GUIOwlWrapper` 实现

2. **添加 Checkpoint 保存**
   - 自动保存训练进度
   - 支持从 checkpoint 恢复

3. **训练可视化**
   - TensorBoard 集成
   - 损失曲线绘制
   - 奖励统计分析

4. **性能优化**
   - 图像压缩
   - 批量推理
   - 异步执行

## 总结

现在你有了一个完整的分布式训练系统:

✅ **服务器**: UI-TARS-2B-SFT 统一推理和训练  
✅ **客户端**: 轻量级 Android 控制器  
✅ **实时更新**: 训练立即影响推理  
✅ **异步训练**: 不阻塞任务执行  
✅ **线程安全**: 并发访问模型  

**开始训练吧!** 🚀
