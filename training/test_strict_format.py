"""
测试严格格式检查的修改
"""

import json

def test_strict_format_check():
    """测试严格的格式检查"""
    
    # 测试用例 1: 正确的格式
    print("=" * 60)
    print("测试 1: 正确的 JSON 格式")
    print("=" * 60)
    
    action_thought = "I need to click the button"
    action_object_str = '{"action": "click", "coordinate": [100, 200]}'
    
    if (not action_thought) or (not action_object_str):
        print("❌ 格式错误")
        reward = -0.5
    else:
        print("✓ 格式正确")
        try:
            action_object = json.loads(action_object_str)
            print(f"✓ JSON 解析成功: {action_object}")
            reward = 0.1
        except json.JSONDecodeError as e:
            print(f"❌ JSON 解析失败: {e}")
            reward = -0.5
    
    print(f"奖励: {reward}\n")
    
    # 测试用例 2: 缺少 thought
    print("=" * 60)
    print("测试 2: 缺少 thought")
    print("=" * 60)
    
    action_thought = ""
    action_object_str = '{"action": "click", "coordinate": [100, 200]}'
    
    if (not action_thought) or (not action_object_str):
        print("❌ 格式错误: thought 或 action 为空")
        reward = -0.5
    else:
        print("✓ 格式正确")
        reward = 0.1
    
    print(f"奖励: {reward}\n")
    
    # 测试用例 3: 错误的 JSON 格式
    print("=" * 60)
    print("测试 3: 错误的 JSON 格式")
    print("=" * 60)
    
    action_thought = "I need to click the button"
    action_object_str = 'Thought: I need to click. Action={"action": "click", "coordinate": [100, 200]}'
    
    if (not action_thought) or (not action_object_str):
        print("❌ 格式错误")
        reward = -0.5
    else:
        print("✓ 格式正确")
        try:
            action_object = json.loads(action_object_str)
            print(f"✓ JSON 解析成功: {action_object}")
            reward = 0.1
        except json.JSONDecodeError as e:
            print(f"❌ JSON 解析失败: {e}")
            reward = -0.5
    
    print(f"奖励: {reward}\n")
    
    # 测试用例 4: 缺少必需字段
    print("=" * 60)
    print("测试 4: 缺少必需字段 (coordinate)")
    print("=" * 60)
    
    action_thought = "I need to click the button"
    action_object_str = '{"action": "click"}'
    
    if (not action_thought) or (not action_object_str):
        print("❌ 格式错误")
        reward = -0.5
    else:
        print("✓ 格式正确")
        try:
            action_object = json.loads(action_object_str)
            print(f"✓ JSON 解析成功: {action_object}")
            
            # 尝试执行 (会失败)
            try:
                x, y = action_object['coordinate']
                print(f"✓ 执行成功: click at ({x}, {y})")
                reward = 0.1
            except KeyError as e:
                print(f"❌ 执行失败: 缺少字段 {e}")
                reward = -0.5
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON 解析失败: {e}")
            reward = -0.5
    
    print(f"奖励: {reward}\n")

if __name__ == "__main__":
    test_strict_format_check()
    
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
修改要点:
1. 严格检查 thought 和 action 是否为空
2. 单独捕获 json.JSONDecodeError
3. 单独捕获执行时的 KeyError 等异常
4. 每种错误都给予明确的 -0.5 奖励

这样可以确保模型在训练早期就学会:
- 必须输出 thought
- 必须输出有效的 JSON
- JSON 必须包含所有必需字段
    """)
