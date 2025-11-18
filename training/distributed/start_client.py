# 快速启动客户端 - Windows

"""
快速启动客户端配置
根据你的实际环境修改这些参数
"""
import subprocess
import sys
import os

# ==================== 配置区域 ====================
# 服务器配置
SERVER_URL = "http://localhost:8000"  # 修改为服务器 IP

# Android 配置
ADB_PATH = r"C:\platform-tools\adb.exe"  # 修改为你的 ADB 路径

# 学生模型配置 (UI-TARS-2B-SFT - 用于执行任务)
STUDENT_MODEL_PATH = r"C:\Users\zhouyx\Desktop\MobileAgent-1\Mobile-Agent-v3\UI-TARS-2B-SFT"

# 教师模型配置 (用于评估和给奖励)
TEACHER_API_KEY = "your_api_key_here"              # Gemini API key
TEACHER_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TEACHER_MODEL = "gemini-2.0-flash-exp"

# 训练参数
MAX_EPOCHS = 5
TASKS_PER_EPOCH = 3
UPDATE_EVERY = 3
# ==================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

cmd = [
    sys.executable,
    os.path.join(SCRIPT_DIR, "client_remote.py"),  # 使用远程推理客户端
    "--server_url", SERVER_URL,
    "--adb_path", ADB_PATH,
    # 不再需要 student_model_path,所有推理在服务器端
    "--teacher_api_key", TEACHER_API_KEY,
    "--teacher_base_url", TEACHER_BASE_URL,
    "--teacher_model", TEACHER_MODEL,
    "--max_epochs", str(MAX_EPOCHS),
    "--tasks_per_epoch", str(TASKS_PER_EPOCH),
    # 不再需要 update_every,后台线程自动更新
]

print(f"启动命令: {' '.join(cmd)}\n")
print("=" * 70)
print("⚠️  请先确保:")
print("  1. 服务器已启动")
print(f"  2. 可以访问 {SERVER_URL}/health")
print("  3. Android 设备已连接 (adb devices)")
print("=" * 70)
input("\n按回车键继续...")

subprocess.run(cmd)
