"""
改进的 Executor 包装器
在原始 prompt 基础上添加少样本示例，提高 JSON 输出质量
"""

# 在 Executor 的 prompt 后面添加的示例
FEW_SHOT_EXAMPLES = """

---
Here are some examples of correct action format:

Example 1 - Click action:
### Thought ###
I need to open the YouTube app to proceed with the task. The YouTube icon is visible at coordinates [850, 220].

### Action ###
{"action": "click", "coordinate": [850, 220]}

### Description ###
Tapping on the YouTube app icon to launch the application.

---
Example 2 - Type action:
### Thought ###
I need to search for 'AI tutorials' in the search bar. The search field is already focused.

### Action ###
{"action": "type", "text": "AI tutorials"}

### Description ###
Typing the search query into the search field.

---
Example 3 - Swipe action:
### Thought ###
I need to scroll down to see more content. I will swipe from the middle of the screen downwards.

### Action ###
{"action": "swipe", "coordinate": [500, 800], "coordinate2": [500, 300]}

### Description ###
Swiping down to scroll through the content.

---
IMPORTANT: 
- Always use lowercase "coordinate", not "Coordinate"
- Coordinates must be arrays with exactly 2 numbers: [x, y]
- Do not add extra brackets or characters
- Follow the exact JSON format shown above

Now, provide your response in the same format:
"""


def add_few_shot_to_prompt(original_prompt: str) -> str:
    """在原始 prompt 中添加少样本示例"""
    # 在最后的格式说明之前插入示例
    if "### Thought ###" in original_prompt:
        parts = original_prompt.rsplit("### Thought ###", 1)
        return parts[0] + FEW_SHOT_EXAMPLES + "\n### Thought ###" + parts[1]
    else:
        return original_prompt + FEW_SHOT_EXAMPLES
