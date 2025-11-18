# 分布式训练设置指南

Mobile-Agent-v3 分布式训练架构,将模型推理和梯度更新分离到不同机器。

## 架构说明

```
机器 A (客户端)                      机器 B (服务器)
- RTX 4060 (8GB VRAM)               - RTX 4090 / A100 (24GB+ VRAM)
- 连接 Android 设备                  - 加载 UI-TARS-2B-SFT 模型
- 执行任务收集轨迹                   - 计算 log_probs
- 推理模式 (不计算梯度)              - 梯度更新
                                    - 保存检查点
         |                               ^
         |  HTTP POST /submit_trajectory |
         +--------------------------------+
```

## 为什么需要分布式训练?

**问题**: 8GB VRAM 无法同时容纳模型推理 + 梯度计算
- 推理模式: ~2GB VRAM
- 推理 + 梯度: ~7-8GB VRAM
- 实际可用: 只有 314MB 剩余

**解决方案**: 
- 客户端 (8GB): 只做推理,收集轨迹数据
- 服务器 (24GB): 加载模型,计算梯度,更新参数

## 机器 B (服务器) 设置

### 1. 环境准备

```bash
# 克隆项目
git clone <repository>
cd Mobile-Agent-v3

# 安装依赖
pip install -r training/requirements.txt
pip install flask torch transformers pillow
```

### 2. 启动训练服务器

```bash
cd training
python training_server.py \
  --model_path ../UI-TARS-2B-SFT \
  --device cuda \
  --load_in_8bit \
  --port 8000
```

**参数说明**:
- `--model_path`: 模型路径
- `--device`: `cuda` 或 `cpu`
- `--load_in_8bit`: 启用 8bit 量化 (推荐)
- `--port`: 服务器端口 (默认 8000)

### 3. 检查服务器状态

```bash
curl http://localhost:8000/health
```

预期输出:
```json
{
  "status": "healthy",
  "gpu_info": "NVIDIA RTX 4090 (24.0GB, Used: 5.2GB)",
  "model_loaded": true,
  "training_stats": {
    "total_updates": 0,
    "total_trajectories": 0,
    "current_loss": 0.0
  }
}
```

## 机器 A (客户端) 设置

### 1. 确保 Android 设备连接

```bash
adb devices
```

应该看到设备列表:
```
List of devices attached
abc123device    device
```

### 2. 启动训练客户端

```bash
cd training
python training_client.py \
  --server_url http://<服务器IP>:8000 \
  --adb_path "C:\platform-tools\adb.exe" \
  --api_key <your_api_key> \
  --base_url <your_api_base_url> \
  --model gemini-2.0-flash-exp \
  --max_epochs 5 \
  --tasks_per_epoch 3 \
  --update_every 3
```

**参数说明**:
- `--server_url`: 训练服务器地址 (注意替换 IP)
- `--adb_path`: ADB 可执行文件路径
- `--api_key`: 推理 API key (用于客户端模型,不同于训练模型)
- `--base_url`: 推理 API base URL
- `--model`: 推理模型名称
- `--max_epochs`: 训练轮数
- `--tasks_per_epoch`: 每轮执行多少任务
- `--update_every`: 每执行 N 个任务后触发模型更新

## 网络配置

### 防火墙设置

**服务器 (机器 B)**:
```bash
# Windows 防火墙
netsh advfirewall firewall add rule name="Training Server" dir=in action=allow protocol=TCP localport=8000

# Linux 防火墙 (ufw)
sudo ufw allow 8000/tcp
```

### 测试连通性

**从客户端测试**:
```bash
# Windows PowerShell
Test-NetConnection -ComputerName <服务器IP> -Port 8000

# Linux/Mac
nc -zv <服务器IP> 8000
```

## 训练流程

### 工作流程

1. **客户端执行任务**:
   - 连接 Android 设备
   - 执行任务,每一步截图 + 动作
   - 收集轨迹 (不计算 log_probs)

2. **提交轨迹到服务器**:
   ```
   POST /submit_trajectory
   {
     "trajectory": {
       "task": "Open YouTube",
       "steps": [
         {"screenshot_path": "...", "action": {...}, "reward": 1.0},
         ...
       ]
     }
   }
   ```

3. **服务器批量更新**:
   - 收集多条轨迹放入队列
   - 客户端调用 `POST /update_model`
   - 服务器重新推理所有步骤,计算 log_probs
   - 计算 REINFORCE 损失
   - 梯度下降更新参数

4. **保存检查点**:
   ```
   POST /save_model
   {
     "save_path": "./checkpoints/epoch_1"
   }
   ```

### 监控训练

**查看服务器统计**:
```bash
curl http://<服务器IP>:8000/stats
```

输出:
```json
{
  "queue_size": 2,
  "training_stats": {
    "total_updates": 5,
    "total_trajectories": 15,
    "current_loss": 0.234,
    "last_update_time": "2025-01-15T10:30:00"
  }
}
```

## 调试建议

### 1. 服务器日志

观察服务器终端输出:
```
======================================================================
开始训练: 3 条轨迹
======================================================================

轨迹 1/3: Open YouTube and search for 'AI tutorials'
  步数: 8, 平均回报: 0.45
  轨迹损失: 0.1234

轨迹 2/3: Create a note with title 'Meeting Notes'
  步数: 5, 平均回报: 0.78
  轨迹损失: 0.0987

...

✅ 模型已更新!
   损失: 0.3567
   总更新次数: 1
======================================================================
```

### 2. 客户端日志

观察任务执行:
```
======================================================================
执行任务: Open YouTube and search for 'AI tutorials'
======================================================================

  Step 1:
    动作: tap
    结果: C
    奖励: -0.1

  Step 2:
    动作: input
    结果: A
    奖励: 1.0

...

✓ 任务执行完成
  总步数: 8
  总奖励: 3.50

📤 提交轨迹到服务器...
  ✓ 轨迹已提交
    队列位置: 1

🔄 触发模型更新...
  ✓ 模型更新成功!
    损失: 0.3567
    处理轨迹数: 3
    总更新次数: 1
```

### 3. 常见问题

**Q: 服务器报错 "CUDA out of memory"**
```
A: 服务器 VRAM 不足。尝试:
   - 启用 8bit 量化 (--load_in_8bit)
   - 减少批次大小 (客户端 --update_every 参数)
   - 使用更大显存的 GPU
```

**Q: 客户端无法连接服务器**
```
A: 检查:
   - 服务器是否启动 (curl http://localhost:8000/health)
   - 防火墙是否开放端口 8000
   - IP 地址是否正确
   - 网络连通性 (ping <服务器IP>)
```

**Q: 模型没有学到东西,loss 不下降**
```
A: 可能原因:
   - 学习率过小/过大 (修改 training_server.py 中 lr=5e-6)
   - 任务太简单,奖励信号不明确
   - 数据量太少,增加 tasks_per_epoch
   - 检查梯度是否为 0 (在服务器打印梯度范数)
```

## 高级配置

### 多客户端训练

可以启动多个客户端同时提交轨迹:

```bash
# 客户端 1
python training_client.py --server_url http://server:8000 ...

# 客户端 2 (不同机器)
python training_client.py --server_url http://server:8000 ...
```

服务器使用 `model_lock` 保证线程安全。

### 自定义奖励函数

修改 `training_client.py` 中的奖励计算:
```python
# 执行动作
result = self.adapter.step(task, state, return_log_probs=False)

# 自定义奖励
if result.get('action_outcome') == 'A':
    reward = 2.0  # 增加成功奖励
elif result.get('action_outcome') == 'invalid':
    reward = -1.0  # 增加惩罚
else:
    reward = -0.05  # 减小中间步骤惩罚
```

### 保存训练日志

服务器端已自动记录统计数据。可以定期保存:
```python
# 在 training_server.py 添加
import json

@app.route('/export_logs', methods=['GET'])
def export_logs():
    with open('training_logs.json', 'w') as f:
        json.dump(training_stats, f, indent=2)
    return jsonify({'success': True})
```

## 性能估算

**单条轨迹处理时间** (24GB GPU):
- 重新推理 (8 步): ~5 秒
- 计算 log_probs: ~2 秒
- 梯度更新: ~1 秒
- **总计**: ~8 秒/轨迹

**训练吞吐量**:
- 3 条轨迹/批次: ~24 秒
- 1 个 epoch (10 任务): ~3 分钟
- 完整训练 (5 epochs): ~15 分钟

## 后续优化

1. **数据并行**: 使用多个服务器分布式训练
2. **异步更新**: 客户端不等待更新完成,持续提交轨迹
3. **经验回放**: 服务器缓存历史轨迹,定期重新采样训练
4. **模型同步**: 定期下载服务器更新的模型到客户端

---

**开始训练!** 🚀
