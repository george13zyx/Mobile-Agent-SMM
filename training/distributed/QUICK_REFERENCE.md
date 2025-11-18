# 分布式训练快速参考卡片 🚀

## 一行命令启动

### 服务器端 (24GB+ VRAM)
```bash
cd training/distributed && python start_server.py
```

### 客户端 (8GB VRAM + Android)
```bash
cd training/distributed && python start_client.py
```

---

## 文件速查

| 文件 | 用途 | 何时使用 |
|------|------|----------|
| `start_server.py` | 启动训练服务器 | 在有大 GPU 的机器上 |
| `start_client.py` | 启动训练客户端 | 在连接 Android 的机器上 |
| `test_connection.py` | 测试网络连通性 | 首次连接前 |
| `test_server.py` | 测试服务器功能 | 服务器启动后 |
| `SETUP.md` | 5分钟快速设置 | 第一次使用 |
| `README.md` | 完整文档 | 深入了解 |

---

## 配置速查

### start_server.py
```python
MODEL_PATH = r"C:\path\to\UI-TARS-2B-SFT"  # ← 改这里
PORT = 8000
DEVICE = "cuda"
```

### start_client.py
```python
SERVER_URL = "http://192.168.1.100:8000"  # ← 改这里
ADB_PATH = r"C:\platform-tools\adb.exe"   # ← 改这里
API_KEY = "your_key"                      # ← 改这里
BASE_URL = "https://api.example.com"      # ← 改这里
```

---

## 测试命令

```bash
# 1. 测试连通性
python test_connection.py --server_ip 192.168.1.100 --port 8000

# 2. 测试服务器
python test_server.py --server_url http://192.168.1.100:8000

# 3. 查看服务器状态 (浏览器)
http://192.168.1.100:8000/health
http://192.168.1.100:8000/stats
```

---

## 防火墙开放

### Windows
```powershell
netsh advfirewall firewall add rule name="Training Server" dir=in action=allow protocol=TCP localport=8000
```

### Linux
```bash
sudo ufw allow 8000/tcp
```

---

## API 端点

| 端点 | 方法 | 用途 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/submit_trajectory` | POST | 提交轨迹 |
| `/update_model` | POST | 触发更新 |
| `/save_model` | POST | 保存模型 |
| `/stats` | GET | 获取统计 |

---

## 故障排查 30 秒

### 连接失败
```bash
# 1. 检查服务器
curl http://服务器IP:8000/health

# 2. 检查防火墙
# Windows: 控制面板 → Windows Defender 防火墙 → 高级设置
# Linux: sudo ufw status

# 3. 测试端口
Test-NetConnection -ComputerName 服务器IP -Port 8000
```

### 显存不足
```python
# server.py 中启用 8bit 量化
--load_in_8bit True
```

### 训练不收敛
```python
# server.py 中调整学习率
lr=5e-6  # 改小或改大
```

---

## 文档快速跳转

- 🚀 **首次使用**: [`SETUP.md`](./SETUP.md)
- 📖 **完整指南**: [`README.md`](./README.md)
- 📁 **整体结构**: [`../FOLDER_STRUCTURE.md`](../FOLDER_STRUCTURE.md)
- ✅ **完成总结**: [`COMPLETION_SUMMARY.md`](./COMPLETION_SUMMARY.md)

---

## 性能参考

**单条轨迹**: ~6 秒
**训练批次** (3轨迹): ~20 秒
**完整 epoch** (10任务): ~3 分钟

---

## 保存模型

```bash
# 自动保存: 每个 epoch 结束
./checkpoints/model_epoch_1/
./checkpoints/model_epoch_2/
...

# 手动保存
curl -X POST http://服务器IP:8000/save_model \
  -H "Content-Type: application/json" \
  -d '{"save_path": "./my_checkpoint"}'
```

---

**打印此卡片放在桌面,随时查阅!** 📋
