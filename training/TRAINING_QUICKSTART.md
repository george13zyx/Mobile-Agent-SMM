# 🚀 Mobile-Agent-v3 训练起步指南

## 📋 已修复的问题

### 1. ✅ JSON 解析失败
**问题**: 模型输出 `{"Coordinate": [x, y][]}` 或 `{"Coordinate": [x, y]}` 导致解析失败

**解决方案**:
- 改进正则表达式支持嵌套结构
- 自动标准化大小写 (`Coordinate` → `coordinate`)
- 自动移除多余括号 (`[][]` → `[]`)

### 2. ✅ 添加少样本学习
**问题**: 模型不知道正确的输出格式

**解决方案**:
- 在 Executor prompt 中添加 3 个示例
- 明确说明 JSON 格式规范
- 强调关键点（小写、数组格式等）

### 3. ✅ 修复参数显示
**问题**: 显示 189 个参数（实际是张量个数）

**解决方案**:
- 计算真实参数数量 (2.21B 总参数)
- 显示可训练参数比例

## ⚙️ 训练配置建议

### 方案 A: 使用量化 + LoRA (推荐，显存友好)

```python
from peft import LoraConfig, get_peft_model

# 1. 加载量化模型
local_model = LocalModelWrapper(
    model_path=MODEL_PATH,
    device='cuda',
    load_in_8bit=True,  # 8bit 量化
)

# 2. 添加 LoRA 适配器
lora_config = LoraConfig(
    r=16,                      # LoRA rank
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

local_model.model = get_peft_model(local_model.model, lora_config)
local_model.model.print_trainable_parameters()
```

**优点**:
- 显存占用低 (~5-6GB)
- 只训练少量参数 (~10M)
- 训练速度快

### 方案 B: 全模型训练（需要更多显存）

```python
local_model = LocalModelWrapper(
    model_path=MODEL_PATH,
    device='cuda',
    load_in_8bit=False,  # 不量化
    torch_dtype='float16'
)

# 可训练参数: ~2.21B（需要 ~15GB 显存）
```

## 🎯 改进训练策略

### 1. 课程学习 (Curriculum Learning)

从简单任务开始：

```python
# 阶段 1: 简单点击任务
easy_tasks = [
    "Click on the Settings icon",
    "Open the Camera app",
]

# 阶段 2: 中等难度（点击 + 滑动）
medium_tasks = [
    "Scroll down to see more apps",
    "Swipe left to see the next page",
]

# 阶段 3: 复杂任务（多步骤）
hard_tasks = [
    "Open YouTube and search for 'AI tutorials'",
    "Create a note with title 'Meeting Notes'",
]
```

### 2. 添加更好的奖励塑形

```python
# 当前奖励
if result.get('action_outcome') == 'A':
    reward = 1.0  # 成功
elif result.get('action_outcome') == 'B':
    reward = -0.5  # 失败（错误页面）
else:
    reward = -0.1  # 失败（无变化）

# 🔧 改进：添加中间奖励
if result['action']['action'] != 'invalid':
    reward += 0.1  # 生成了有效动作格式就给小奖励
    
if 'coordinate' in result['action']:
    reward += 0.1  # 成功提取坐标就给小奖励
```

### 3. 使用行为克隆预训练

在强化学习之前，先用人工示范数据进行监督学习：

```python
# 收集人工示范
demonstrations = [
    {
        'screenshot': 'path/to/img.png',
        'instruction': 'Open YouTube',
        'action': {'action': 'click', 'coordinate': [850, 220]}
    },
    # ... 更多示范
]

# 监督学习
for demo in demonstrations:
    # 让模型学习正确的动作
    loss = model.compute_loss(demo['screenshot'], demo['instruction'], demo['action'])
    loss.backward()
    optimizer.step()
```

## 🚀 快速开始

### 1. 测试改进后的代码

```powershell
cd C:\Users\zhouyx\Desktop\MobileAgent-1\Mobile-Agent-v3\training
conda activate smol
python .\example_local_model_training.py
```

### 2. 观察输出

现在应该看到：
- ✅ JSON 成功提取和解析
- ✅ 完整的 Manager → Executor → Reflector 循环
- ✅ 正确的动作执行

### 3. 如果仍然失败

**方案 1: 降低温度**
```python
# 在 LocalModelWrapper.predict_mm 中
temperature=0.0  # 使用贪婪解码，输出更确定
```

**方案 2: 增加 max_new_tokens**
```python
max_new_tokens=4096  # 给模型更多空间生成完整输出
```

**方案 3: 使用更强的模型进行蒸馏**
```python
# 先用 GPT-4 收集高质量轨迹
teacher_model = GUIOwlWrapper(api_key, base_url, 'gpt-4')

# 然后让学生模型学习
student_model.learn_from_teacher(teacher_trajectories)
```

## 📊 预期结果

修复后，你应该看到：

```
Step 1:
### Manager (规划) ... ###
Plan: Tap on the YouTube app icon...

### Executor (执行) ... ###
✓ 成功提取 JSON: {"action":"click", "coordinate":[848, 214]}
Thought: I will tap on the YouTube icon...
Action: {"action":"click", "coordinate":[848, 214]}
Description: Tapping on YouTube icon

### Reflector (反思) ... ###
Reflection outcome: A
Error description: None
```

## 🎓 进阶技巧

1. **使用 Weights & Biases 追踪**: 记录每个 epoch 的成功率
2. **早停策略**: 当模型开始退化时停止训练
3. **集成学习**: 训练多个学生，取最优动作
4. **对抗训练**: 让模型对截图扰动更鲁棒

祝训练顺利！🎉
