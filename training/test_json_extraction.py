"""测试 JSON 提取逻辑"""
import re
import json

# 测试用例
test_cases = [
    {
        "name": "正常格式（小写 coordinate）",
        "output": '{"action":"click", "coordinate": [848, 214]}'
    },
    {
        "name": "大写 Coordinate",
        "output": '{"action":"click", "Coordinate": [844, 216]}'
    },
    {
        "name": "多余括号",
        "output": '{"Coordinate": [466, 81][]}'
    },
    {
        "name": "混合在文本中",
        "output": 'Thought The user has requested... Action: click(coordinate): {"Coordinate": [844, 216]}'
    },
    {
        "name": "Swipe 动作",
        "output": '{"action": "swipe", "coordinate": [500, 800], "coordinate2": [500, 300]}'
    }
]

print("="*70)
print("JSON 提取和修复测试")
print("="*70)

for i, test in enumerate(test_cases, 1):
    print(f"\n测试 {i}: {test['name']}")
    print("-" * 70)
    print(f"原始输出: {test['output']}")
    
    # 提取 JSON
    json_match = re.search(r'\{[^{}]*(?:\[[^\]]*\])?[^{}]*\}', test['output'])
    if json_match:
        json_str = json_match.group(0)
        print(f"✓ 提取 JSON: {json_str}")
        
        # 标准化
        json_str = json_str.replace('"Coordinate"', '"coordinate"')
        json_str = json_str.replace('"Coordinate2"', '"coordinate2"')
        json_str = re.sub(r'\]\[\]', ']', json_str)
        print(f"✓ 标准化后: {json_str}")
        
        # 解析
        try:
            parsed = json.loads(json_str)
            print(f"✓ 解析成功: {parsed}")
        except Exception as e:
            print(f"✗ 解析失败: {e}")
    else:
        print("✗ 无法提取 JSON")

print("\n" + "="*70)
