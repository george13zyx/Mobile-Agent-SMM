"""
快速启动服务器 - Windows
"""
import subprocess
import sys
import os

# 获取项目根目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

MODEL_PATH = os.path.join(PROJECT_ROOT, "UI-TARS-2B-SFT")
PORT = 8000
DEVICE = "cuda"

cmd = [
    sys.executable,
    os.path.join(SCRIPT_DIR, "server.py"),
    "--model_path", MODEL_PATH,
    "--device", DEVICE,
    "--port", str(PORT),
    "--load_in_8bit", "True"
]

print(f"启动命令: {' '.join(cmd)}\n")
subprocess.run(cmd)
