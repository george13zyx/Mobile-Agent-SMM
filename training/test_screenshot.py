"""测试 ADB 截图功能"""
import sys
import os

# Add project paths
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mobile_v3_path = os.path.join(project_root, 'mobile_v3')
sys.path.insert(0, mobile_v3_path)

from utils.android_controller import AndroidController

# ADB 路径
ADB_PATH = r"C:\Users\zhouyx\AppData\Local\Android\Sdk\platform-tools\adb.exe"

# 创建控制器
controller = AndroidController(ADB_PATH)

# 测试截图
test_path = r"C:\Users\zhouyx\Desktop\test_screenshot2.png"
print(f"测试截图，保存到: {test_path}")

success = controller.get_screenshot(test_path)

if success:
    print(f"✓ 截图成功！文件保存在: {test_path}")
else:
    print(f"✗ 截图失败！")
    print(f"  - 文件是否存在: {os.path.exists(test_path)}")
