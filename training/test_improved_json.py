"""
测试改进的 JSON 提取
"""
import re

test_cases = [
    {
        "name": "Action= 格式",
        "text": "Thought I need to open... Action={ \"action\": \"click\", \"coordinate\": [850, 220] } Description Tapping..."
    },
    {
        "name": "Action: 格式",
        "text": "Thought... Action: {\"action\": \"click\", \"coordinate\": [850, 220]} Description..."
    },
    {
        "name": "直接 JSON",
        "text": "{\"action\": \"click\", \"coordinate\": [850, 220]}"
    },
]

patterns = [
    r'\{[^{}]*(?:\[[^\]]*\])?[^{}]*\}',  # 简单 JSON
    r'Action\s*[=:]\s*(\{[^{}]*(?:\[[^\]]*\])?[^{}]*\})',  # Action={...}
    r'\{["\']action["\']\s*:\s*["\'][^"\']+["\'][^}]*\}',  # {"action": ...}
]

print("="*70)
print("测试改进的 JSON 提取")
print("="*70)

for i, test in enumerate(test_cases, 1):
    print(f"\n测试 {i}: {test['name']}")
    print("-"*70)
    print(f"输入: {test['text'][:80]}...")
    
    found = False
    for j, pattern in enumerate(patterns):
        match = re.search(pattern, test['text'], re.IGNORECASE)
        if match:
            result = match.group(1) if match.lastindex else match.group(0)
            print(f"✓ 模式 {j+1} 匹配: {result}")
            found = True
            break
    
    if not found:
        print("✗ 没有模式匹配")

print("\n" + "="*70)
