# 显存限制分析与解决方案

## 📊 当前硬件状况

```
GPU: NVIDIA GeForce RTX 4060 Laptop
总显存: 8188 MB (8 GB)
已使用: 7874 MB
剩余:   314 MB  ← 非常紧张!
利用率: 96.2%
```

## ⚠️ 问题诊断

### 启用梯度更新的显存需求

| 操作 | 显存需求 | 说明 |
|------|---------|------|
| 模型权重 (8bit) | ~1.5 GB | 已加载 |
| 推理 (无梯度) | ~2 GB | 当前模式 ✓ |
| 推理 (有梯度) | ~5 GB | 需要保留计算图 |
| 反向传播 + 优化器 | ~7 GB | 需要存储梯度和优化器状态 |

**结论**: 剩余 314 MB 无法满足额外的 ~5 GB 需求!

## 🚫 为什么不能直接启用 `return_log_probs=True`

```python
# 会导致 OOM (Out of Memory)
result = adapter.step(task, state, return_log_probs=True)
# ❌ CUDA out of memory. Tried to allocate 1.50 GiB
```

### 显存占用分解

```
当前 (推理模式):
├─ 模型加载: 1.5 GB
├─ 输入处理: 0.1 GB  
├─ 前向传播: 0.5 GB
└─ 总计: ~2 GB ✓

启用梯度 (训练模式):
├─ 模型加载: 1.5 GB
├─ 输入处理: 0.1 GB
├─ 前向传播 (保留图): 1.5 GB  ← 增加!
├─ 梯度存储: 1.5 GB  ← 新增!
├─ 优化器状态: 2.0 GB  ← 新增!
└─ 总计: ~6.6 GB ✗ (超出 8 GB)
```

## 💡 解决方案对比

### 方案 1: 离线更新 (当前实现) ⭐ 推荐

**原理**: 先执行任务收集轨迹,任务结束后再重新推理计算梯度

```python
# Phase 1: 执行任务 (推理模式,不保留梯度)
for step in range(max_steps):
    result = adapter.step(task, state, return_log_probs=False)
    trajectory_actions.append(result)  # 只保存动作和奖励

# Phase 2: 任务结束后,重新推理计算梯度
for action in trajectory_actions:
    log_prob = compute_log_prob_offline(action)  # 分批计算
    loss = -log_prob * reward
    loss.backward()
    
optimizer.step()
```

**优点**:
- ✅ 显存友好: 不需要在执行过程中保留计算图
- ✅ 灵活: 可以选择性更新 (只更新有效动作)
- ✅ 稳定: 不会因为显存不足而崩溃

**缺点**:
- ❌ 需要重新推理 (多一次前向传播)
- ❌ 实现复杂度高

**显存需求**: ~2 GB (执行) + ~3 GB (更新) = ~5 GB 总计

### 方案 2: 梯度累积

**原理**: 不是每步都更新,而是累积多步梯度后再更新

```python
accumulation_steps = 4

for step in range(max_steps):
    result = adapter.step(task, state, return_log_probs=True)
    loss = compute_loss(result)
    loss = loss / accumulation_steps  # 缩放损失
    loss.backward()  # 梯度累积
    
    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**优点**:
- ✅ 简单: 不需要离线重新推理
- ✅ 标准做法: 广泛使用

**缺点**:
- ❌ 仍需保留梯度: 每步仍需 ~5 GB
- ❌ 不适合当前显存

**显存需求**: ~5 GB (仍然不够!)

### 方案 3: 减小 batch size / 序列长度

**原理**: 减小模型输入大小

```python
# 减小图像分辨率
image = image.resize((224, 224))  # 从 (448, 448)

# 减小最大生成长度
max_new_tokens = 50  # 从 100
```

**优点**:
- ✅ 能减少一些显存
- ✅ 实现简单

**缺点**:
- ❌ 效果下降: 图像信息丢失
- ❌ 节省有限: 只能节省 ~500 MB

**显存需求**: ~2 GB → ~1.5 GB (仍需 ~5 GB 用于梯度)

### 方案 4: 使用更大的 GPU (终极方案) 🚀

**推荐配置**:
- RTX 4090 (24 GB)
- A100 (40/80 GB)
- H100 (80 GB)

**效果**:
- ✅ 完全解决显存问题
- ✅ 可以增大 batch size
- ✅ 训练速度更快

### 方案 5: 量化优化器 (bnb)

```python
import bitsandbytes as bnb

optimizer = bnb.optim.AdamW8bit(  # 8bit 优化器
    model.parameters(),
    lr=5e-6
)
```

**节省**: ~1 GB (优化器状态从 2GB → 1GB)

**显存需求**: ~6.6 GB → ~5.6 GB (仍然不够!)

## 🎯 当前策略

**阶段 1: 数据收集 (当前)** ✓
```python
# 只收集轨迹,不更新模型
return_log_probs = False
# 显存需求: ~2 GB ✓
```

**目标**: 
- 验证环境和任务执行正常
- 收集训练数据
- 测试模型输出质量

**阶段 2: 小规模训练 (未来)**
```python
# 实现离线更新或使用更大 GPU
return_log_probs = True (离线模式)
# 显存需求: ~5-6 GB
```

**目标**:
- 真正更新模型参数
- 验证训练效果

## 📈 建议的训练路径

### 立即可做 (当前 8GB 显存)

1. ✅ **收集高质量轨迹**
   - 使用当前设置运行多个任务
   - 保存所有执行日志和截图
   - 统计成功率和错误模式

2. ✅ **分析模型行为**
   - 检查 invalid 动作的频率
   - 分析哪些任务容易失败
   - 优化 prompt 和 few-shot 示例

3. ✅ **准备训练数据**
   - 筛选高质量轨迹
   - 构建训练集
   - 为后续训练做准备

### 未来可做 (需要更大显存)

1. **实现离线更新**
   - 重新推理计算 log_probs
   - 分批更新避免 OOM
   - 估计需要 12-16 GB 显存

2. **租用云 GPU**
   - AutoDL / 恒源云 (RTX 4090, 3-4 元/小时)
   - Google Colab Pro (A100)
   - AWS / Azure

3. **完整训练**
   - 使用 GRPO + KD
   - k=4 个学生并行
   - 需要 24+ GB 显存

## 🔍 监控建议

运行训练时监控显存:

```bash
# 实时监控
watch -n 1 nvidia-smi

# 或在 Python 中
import torch
print(f"已分配: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"已缓存: {torch.cuda.memory_reserved()/1e9:.2f} GB")
```

## 📚 参考

- [PyTorch 显存优化](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [Gradient Accumulation](https://huggingface.co/docs/transformers/perf_train_gpu_one#gradient-accumulation)
- [8bit Optimizers](https://github.com/TimDettmers/bitsandbytes)
