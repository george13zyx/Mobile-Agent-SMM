# 分布式训练快速设置指南

5 分钟快速部署 Mobile-Agent-v3 分布式训练系统。

## 架构概述

```
┌─────────────────────┐         ┌─────────────────────┐
│ 机器 A (客户端)      │ HTTP    │ 机器 B (服务器)      │
│ • 8GB VRAM          │ ─────>  │ • 24GB+ VRAM        │
│ • Android 设备      │  轨迹    │ • 梯度计算          │
│ • 推理模式          │         │ • 参数更新          │
└─────────────────────┘         └─────────────────────┘
```

## 前置要求

### 机器 A (客户端)
- GPU: RTX 4060/3060 等 (8GB VRAM)
- OS: Windows/Linux
- Python: 3.8+
- 外设: Android 设备 + USB 连接
- 软件: ADB 工具

### 机器 B (服务器)
- GPU: RTX 4090/A100 等 (24GB+ VRAM)
- OS: Windows/Linux
- Python: 3.8+
- 网络: 与客户端在同一局域网

## 安装步骤

### 1. 服务器端 (机器 B)

```bash
# 克隆项目
git clone <repository>
cd Mobile-Agent-v3

# 安装依赖
pip install -r training/requirements.txt
pip install flask torch transformers pillow

# 确认 GPU 可用
python -c "import torch; print(torch.cuda.is_available())"
```

### 2. 客户端 (机器 A)

```bash
# 克隆项目
git clone <repository>
cd Mobile-Agent-v3

# 安装依赖
pip install -r training/requirements.txt
pip install requests

# 确认 Android 连接
adb devices
```

## 配置

### 1. 服务器配置

编辑 `training/distributed/start_server.py`:

```python
MODEL_PATH = r"C:\path\to\UI-TARS-2B-SFT"  # 修改为实际模型路径
PORT = 8000                                 # 端口号
DEVICE = "cuda"                             # 或 "cpu"
```

### 2. 客户端配置

编辑 `training/distributed/start_client.py`:

```python
SERVER_URL = "http://192.168.1.100:8000"   # 修改为服务器 IP
ADB_PATH = r"C:\platform-tools\adb.exe"    # 修改为 ADB 路径
API_KEY = "your_api_key"                   # 推理 API key
BASE_URL = "https://api.example.com"       # 推理 API URL
```

### 3. 防火墙配置

**Windows 服务器**:
```powershell
netsh advfirewall firewall add rule name="Training Server" dir=in action=allow protocol=TCP localport=8000
```

**Linux 服务器**:
```bash
sudo ufw allow 8000/tcp
```

## 启动

### 步骤 1: 启动服务器 (机器 B)

```bash
cd training/distributed
python start_server.py
```

预期输出:
```
======================================================================
初始化训练服务器
======================================================================
GPU: NVIDIA RTX 4090 (24.0GB, Used: 5.2GB)
模型路径: C:\path\to\UI-TARS-2B-SFT
8bit 量化: True
可训练参数: 2.00B (2,000,000,000)
======================================================================

🚀 训练服务器启动在 http://0.0.0.0:8000
   健康检查: http://0.0.0.0:8000/health
   训练统计: http://0.0.0.0:8000/stats
```

### 步骤 2: 测试连通性 (机器 A)

```bash
cd training/distributed
python test_connection.py --server_ip 192.168.1.100 --port 8000
```

如果所有测试通过,继续下一步。

### 步骤 3: 启动客户端 (机器 A)

```bash
cd training/distributed
python start_client.py
```

客户端会:
1. 连接服务器
2. 执行任务收集轨迹
3. 提交轨迹到服务器
4. 定期触发模型更新

## 监控

### 查看服务器统计

在浏览器打开: `http://服务器IP:8000/stats`

或使用 curl:
```bash
curl http://192.168.1.100:8000/stats
```

### 查看服务器日志

观察服务器终端输出,会显示:
- 接收的轨迹数量
- 训练损失
- 更新次数

### 查看客户端日志

观察客户端终端输出,会显示:
- 任务执行进度
- 动作和奖励
- 提交状态

## 常见问题

### 1. 客户端无法连接服务器

**症状**: `Connection refused` 或 `Timeout`

**解决**:
- 检查服务器是否启动
- 检查 IP 地址是否正确
- 检查防火墙是否开放端口
- 使用 `test_connection.py` 诊断

### 2. 服务器 CUDA out of memory

**症状**: `CUDA out of memory` 错误

**解决**:
- 确保使用 8bit 量化 (`--load_in_8bit True`)
- 减少批次大小 (客户端 `--update_every` 参数)
- 使用更大显存的 GPU

### 3. 模型没有学到东西

**症状**: Loss 不下降,模型表现不改善

**解决**:
- 检查奖励信号是否合理
- 增加训练数据量
- 调整学习率 (编辑 `server.py` 中的 `lr` 参数)
- 检查梯度是否为 0

### 4. 训练速度太慢

**症状**: 每个轨迹处理时间过长

**解决**:
- 检查网络延迟 (使用 `test_connection.py`)
- 减少每个任务的最大步数
- 使用更快的 GPU
- 考虑异步更新模式

## 高级配置

### 修改学习率

编辑 `training/distributed/server.py`:

```python
optimizer = torch.optim.AdamW(
    model_wrapper.get_parameters(),
    lr=5e-6,        # 修改这里
    weight_decay=0.01
)
```

### 修改训练参数

客户端启动参数:

```bash
python client.py \
  --server_url http://192.168.1.100:8000 \
  --adb_path /path/to/adb \
  --api_key <key> \
  --base_url <url> \
  --model gemini-2.0-flash-exp \
  --max_epochs 10 \           # 训练轮数
  --tasks_per_epoch 5 \       # 每轮任务数
  --update_every 3            # 每 N 个任务更新一次
```

### 保存模型检查点

客户端会在每个 epoch 结束时自动保存模型。

也可以手动保存:

```bash
curl -X POST http://192.168.1.100:8000/save_model \
  -H "Content-Type: application/json" \
  -d '{"save_path": "./checkpoints/manual_save"}'
```

## 性能参考

**单条轨迹处理** (24GB GPU):
- 重新推理: ~5 秒
- 梯度更新: ~1 秒
- **总计**: ~6-8 秒/轨迹

**训练吞吐量**:
- 3 轨迹/批次: ~20 秒
- 1 epoch (10 任务): ~2-3 分钟
- 完整训练 (10 epochs): ~25 分钟

## 获取帮助

- 详细文档: [`README.md`](./README.md)
- 测试服务器: `python test_server.py --server_url <url>`
- 测试连接: `python test_connection.py --server_ip <ip>`

---

**准备好了吗? 开始训练!** 🚀
