# 严格格式检查修复说明

## 问题描述

在训练早期,模型经常生成不符合 JSON 格式的输出,例如:

```
Thought: I need to open the YouTube app to proceed with the task. The YouTube icon is visible at coordinates [850, 220]. Tapping on this icon will launch the YouTube application, allowing me to search for 'AI tutorials'. Action={ "action": "click", "coordinate": [850, 220] }
```

这种输出混合了 Thought 和 Action,无法被 `json.loads()` 解析。

之前的代码尝试使用正则表达式从各种格式中提取 JSON,但这会导致模型学不到正确的格式。

## 解决方案

参考 `run_mobileagentv3.py` 的严格处理方式,做了以下修改:

### 1. 移除了复杂的 JSON 提取逻辑

**修改前** (尝试从各种格式中提取 JSON):
```python
if not action_object_str or '{' not in action_object_str:
    print("⚠️  尝试从原始输出中提取 JSON...")
    patterns = [
        r'\{[^{}]*(?:\[[^\]]*\])?[^{}]*\}',
        r'Action\s*[=:]\s*(\{[^{}]*(?:\[[^\]]*\])?[^{}]*\})',
        ...
    ]
    for pattern in patterns:
        # 尝试提取...
```

**修改后** (严格检查,失败立即返回):
```python
# 严格检查格式,如果不符合立即返回 invalid
if (not action_thought) or (not action_object_str):
    print('❌ 动作输出格式不正确: thought 或 action 为空')
    return {
        'action': {'action': 'invalid'},
        'observation': 'Invalid action format - missing thought or action',
        'reward': -0.5,  # 给予很差的奖励
        ...
    }
```

### 2. 严格的 JSON 解析

**修改前** (用通用 Exception 捕获所有错误):
```python
try:
    action_object = json.loads(action_object_str)
    # ... 执行动作 ...
except Exception as e:
    # 处理所有错误...
```

**修改后** (单独处理 JSON 解析错误):
```python
try:
    action_object = json.loads(action_object_str)
except json.JSONDecodeError as e:
    print(f'❌ JSON 解析失败: {e}')
    return {
        'action': {'action': 'invalid'},
        'observation': f'JSON parse error: {str(e)}',
        'reward': -0.5,
        ...
    }

# 执行动作时的错误单独处理
try:
    if action_object['action'] == "click":
        self.controller.tap(...)
    # ...
except Exception as e:
    return {
        'action': {'action': 'invalid'},
        'observation': f'Execution error: {str(e)}',
        'reward': -0.5,
        ...
    }
```

### 3. 添加立即奖励机制

在 `TrajectoryStep` 数据类中添加了 `immediate_reward` 字段:

```python
@dataclass
class TrajectoryStep:
    # ... 其他字段 ...
    immediate_reward: float = 0.0  # 立即奖励,用于 invalid 动作等
```

在 step 返回值中计算立即奖励:

```python
# 计算立即奖励
immediate_reward = 0.0
if action_outcome == "A":
    immediate_reward = 0.1   # 成功执行
elif action_outcome == "B":
    immediate_reward = -0.3  # 导致错误页面
elif action_outcome == "C":
    immediate_reward = -0.1  # 无变化

# Invalid 动作固定为 -0.5
```

## 效果

1. **格式错误立即惩罚**: 当模型输出不符合格式时,立即给予 -0.5 的奖励
2. **快速学习正确格式**: 模型会在训练早期就学会输出正确的 JSON 格式
3. **清晰的错误信息**: 打印明确的错误信息,方便调试

## 奖励设计

| 情况 | 奖励值 | 说明 |
|------|--------|------|
| 格式错误 (thought/action 为空) | -0.5 | 最严重的惩罚 |
| JSON 解析失败 | -0.5 | 最严重的惩罚 |
| 执行错误 (KeyError 等) | -0.5 | 最严重的惩罚 |
| 结果 C (无变化) | -0.1 | 轻微惩罚 |
| 结果 B (错误页面) | -0.3 | 中等惩罚 |
| 结果 A (成功) | +0.1 | 奖励 |

## 参考

- `mobile_v3/run_mobileagentv3.py`: 原始的严格格式处理逻辑
- 第 273-293 行: 格式检查
- 第 301-323 行: JSON 解析
- 第 373-404 行: 执行错误处理

## 修改的文件

1. `training/adapters/mobile_v3_adapter.py`: 主要修改
2. `training/student_population.py`: 添加 `immediate_reward` 字段
