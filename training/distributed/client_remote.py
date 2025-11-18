"""
训练客户端 (远程推理版本) - 在有 Android 设备的机器上运行

架构说明:
- 客户端不加载 UI-TARS-2B-SFT 模型 (无需 GPU)
- 所有推理通过服务器的 /get_action 端点
- 使用 Teacher API (Gemini) 进行评估
- 将 (screenshot, action, reward) 发送到服务器训练队列

职责:
1. 连接 Android 设备,截图和执行动作
2. 调用服务器推理端点获取动作
3. 调用 Teacher API 评估执行结果
4. 提交训练数据到服务器

运行:
    python client_remote.py \\
        --server_url http://server_ip:8000 \\
        --adb_path /path/to/adb \\
        --teacher_api_key YOUR_GEMINI_KEY \\
        --teacher_base_url https://generativelanguage.googleapis.com/v1beta \\
        --teacher_model gemini-2.0-flash-exp
"""

import os
import sys
import argparse
import requests
import json
import time
import base64
from io import BytesIO
from typing import Dict, List, Any
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入 AndroidController
mobile_v3_path = os.path.join(project_root, 'mobile_v3')
sys.path.insert(0, mobile_v3_path)
from utils.android_controller import AndroidController


class RemoteInferenceClient:
    """远程推理训练客户端 (无本地模型)"""
    
    def __init__(
        self,
        server_url: str,
        adb_path: str,
        teacher_api_key: str,
        teacher_base_url: str,
        teacher_model: str
    ):
        self.server_url = server_url.rstrip('/')
        self.adb_path = adb_path
        self.teacher_api_key = teacher_api_key
        self.teacher_base_url = teacher_base_url
        self.teacher_model = teacher_model
        
        self.controller = None
        self.session = requests.Session()
        
        print("\n🚀 远程推理客户端初始化")
        print(f"   服务器: {self.server_url}")
        print(f"   Teacher 模型: {self.teacher_model}")
        
    def check_server_health(self):
        """检查服务器健康状态"""
        try:
            response = self.session.get(f"{self.server_url}/health", timeout=5)
            response.raise_for_status()
            data = response.json()
            print(f"\n✓ 服务器连接成功!")
            print(f"  状态: {data['status']}")
            print(f"  GPU: {data['gpu_info']}")
            print(f"  模型加载: {data['model_loaded']}")
            return True
        except Exception as e:
            print(f"\n✗ 服务器连接失败: {e}")
            return False
    
    def initialize_controller(self):
        """初始化 Android 控制器"""
        self.controller = AndroidController(self.adb_path)
        print("✓ Android 控制器初始化完成")
    
    def get_screenshot_base64(self) -> str:
        """获取截图并转换为 base64"""
        # 截图
        screenshot_path = self.controller.get_screenshot()
        
        # 读取并转换为 base64
        from PIL import Image
        image = Image.open(screenshot_path).convert('RGB')
        
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        
        return base64.b64encode(img_bytes).decode('utf-8')
    
    def call_remote_inference(self, task: str, screenshot_b64: str) -> Dict[str, Any]:
        """
        调用服务器推理端点获取动作
        
        Args:
            task: 任务描述
            screenshot_b64: base64 编码的截图
            
        Returns:
            {
                "action": {...},
                "thought": "...",
                "success": true
            }
        """
        try:
            response = self.session.post(
                f"{self.server_url}/get_action",
                json={
                    'task': task,
                    'screenshot': screenshot_b64,
                    'history': []
                },
                timeout=30
            )
            response.raise_for_status()
            return response.json()
            
        except Exception as e:
            print(f"⚠️  远程推理失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'action': {'action': 'invalid'}
            }
    
    def call_teacher_evaluation(self, task: str, screenshot_b64: str, action: Dict) -> str:
        """
        调用 Teacher API 评估动作执行结果
        
        Returns:
            outcome: 'A' (完美) / 'B' (部分成功) / 'C' (失败)
        """
        try:
            # 这里简化处理,实际需要调用 Gemini API
            # 可以参考 GUIOwlWrapper 的实现
            
            # TODO: 实现真实的 Teacher API 调用
            # 目前返回默认值
            if action.get('action') == 'invalid':
                return 'C'
            
            # 简单启发式评估 (生产环境应该调用真实 API)
            return 'B'
            
        except Exception as e:
            print(f"⚠️  Teacher 评估失败: {e}")
            return 'C'
    
    def submit_step(self, task: str, screenshot_b64: str, action: Dict, reward: float, outcome: str) -> bool:
        """
        提交步骤到服务器训练队列
        
        Args:
            task: 任务描述
            screenshot_b64: base64 编码的截图
            action: 执行的动作
            reward: 奖励值
            outcome: Teacher 评估结果
        """
        try:
            response = self.session.post(
                f"{self.server_url}/record_step",
                json={
                    'task': task,
                    'screenshot': screenshot_b64,
                    'action': action,
                    'reward': reward,
                    'outcome': outcome
                },
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            
            if data['success']:
                print(f"    ✓ 步骤已记录 (队列: {data['queue_size']})")
                return True
            else:
                print(f"    ✗ 记录失败: {data.get('error')}")
                return False
                
        except Exception as e:
            print(f"    ✗ 提交失败: {e}")
            return False
    
    def execute_task(self, task: str, max_steps: int = 15) -> Dict[str, Any]:
        """
        执行单个任务
        
        流程:
        1. 获取截图 (base64)
        2. 调用服务器推理 → action
        3. 执行动作
        4. 调用 Teacher 评估 → reward
        5. 提交到服务器训练队列
        
        Returns:
            trajectory: 轨迹数据统计
        """
        print(f"\n{'='*70}")
        print(f"执行任务: {task}")
        print(f"{'='*70}")
        
        trajectory = {
            'task': task,
            'steps': 0,
            'total_reward': 0.0,
            'start_time': datetime.now().isoformat()
        }
        
        for step in range(max_steps):
            print(f"\n  Step {step + 1}:")
            
            try:
                # 1. 获取截图
                screenshot_b64 = self.get_screenshot_base64()
                print(f"    截图大小: {len(screenshot_b64) / 1024:.1f} KB")
                
                # 2. 远程推理
                print(f"    调用服务器推理...")
                result = self.call_remote_inference(task, screenshot_b64)
                
                if not result.get('success'):
                    print(f"    ⚠️  推理失败: {result.get('error')}")
                    break
                
                action = result['action']
                thought = result.get('thought', '')
                print(f"    动作: {action.get('action')}")
                if thought:
                    print(f"    思考: {thought[:100]}...")
                
                # 3. 执行动作
                if action.get('action') == 'tap':
                    coord = action.get('coordinate', [0, 0])
                    self.controller.tap(coord[0], coord[1])
                elif action.get('action') == 'text':
                    text = action.get('text', '')
                    self.controller.input_text(text)
                elif action.get('action') == 'swipe':
                    direction = action.get('direction', 'up')
                    self.controller.swipe(direction)
                elif action.get('action') == 'back':
                    self.controller.back()
                elif action.get('action') == 'invalid':
                    print(f"    ⚠️  检测到 invalid 动作")
                    break
                
                time.sleep(2)  # 等待界面响应
                
                # 4. Teacher 评估
                outcome = self.call_teacher_evaluation(task, screenshot_b64, action)
                
                # 计算奖励
                if outcome == 'A':
                    reward = 1.0
                elif outcome == 'B':
                    reward = 0.5
                else:
                    reward = -0.1
                
                print(f"    评估: {outcome} → 奖励: {reward}")
                
                # 5. 提交到训练队列
                self.submit_step(task, screenshot_b64, action, reward, outcome)
                
                # 更新统计
                trajectory['steps'] += 1
                trajectory['total_reward'] += reward
                
                # 如果完成或失败,终止
                if outcome == 'A':
                    print(f"\n  ✓ 任务完成!")
                    break
                    
            except Exception as e:
                print(f"    ✗ 步骤执行失败: {e}")
                import traceback
                traceback.print_exc()
                break
        
        trajectory['end_time'] = datetime.now().isoformat()
        
        print(f"\n✓ 任务执行完成")
        print(f"  总步数: {trajectory['steps']}")
        print(f"  总奖励: {trajectory['total_reward']:.2f}")
        
        return trajectory
    
    def get_server_stats(self) -> Dict[str, Any]:
        """获取服务器统计"""
        try:
            response = self.session.get(f"{self.server_url}/stats", timeout=5)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"获取统计失败: {e}")
            return {}


def main():
    parser = argparse.ArgumentParser(description="Mobile-Agent-v3 远程推理训练客户端")
    parser.add_argument("--server_url", type=str, required=True, 
                        help="训练服务器 URL (http://ip:port)")
    parser.add_argument("--adb_path", type=str, required=True, 
                        help="ADB 路径")
    parser.add_argument("--teacher_api_key", type=str, required=True, 
                        help="Teacher API key (Gemini)")
    parser.add_argument("--teacher_base_url", type=str, 
                        default="https://generativelanguage.googleapis.com/v1beta",
                        help="Teacher API base URL")
    parser.add_argument("--teacher_model", type=str, 
                        default="gemini-2.0-flash-exp",
                        help="Teacher 模型")
    parser.add_argument("--max_epochs", type=int, default=5, 
                        help="训练轮数")
    parser.add_argument("--tasks_per_epoch", type=int, default=3, 
                        help="每轮任务数")
    
    args = parser.parse_args()
    
    print("="*70)
    print("Mobile-Agent-v3 远程推理训练客户端")
    print("="*70)
    
    # 创建客户端
    client = RemoteInferenceClient(
        server_url=args.server_url,
        adb_path=args.adb_path,
        teacher_api_key=args.teacher_api_key,
        teacher_base_url=args.teacher_base_url,
        teacher_model=args.teacher_model
    )
    
    # 检查服务器
    if not client.check_server_health():
        print("\n✗ 无法连接到服务器,请检查服务器是否运行")
        return
    
    # 初始化控制器
    client.initialize_controller()
    
    # 任务池
    task_pool = [
        "Open YouTube and search for 'AI tutorials'",
        "Create a note with title 'Meeting Notes'",
        "Check the weather in New York",
        "Set an alarm for 8:00 AM",
        "Search for 'restaurants nearby' in Maps",
    ]
    
    print(f"\n📚 任务池: {len(task_pool)} 个任务")
    print(f"🔄 实时更新: 每个步骤后自动更新模型\n")
    
    # 训练循环
    total_tasks = 0
    
    for epoch in range(args.max_epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{args.max_epochs}")
        print(f"{'='*70}")
        
        for task_idx, task in enumerate(task_pool[:args.tasks_per_epoch]):
            total_tasks += 1
            
            # 执行任务 (自动提交步骤到服务器)
            trajectory = client.execute_task(task, max_steps=15)
            
            # 显示统计
            stats = client.get_server_stats()
            if stats:
                print(f"\n📊 服务器统计:")
                print(f"  训练队列: {stats.get('queue_size', 0)}")
                training_stats = stats.get('training_stats', {})
                if training_stats:
                    print(f"  总更新次数: {training_stats.get('total_updates', 0)}")
                    print(f"  当前损失: {training_stats.get('current_loss', 0.0):.4f}")
                    print(f"  最后更新: {training_stats.get('last_update_time', 'N/A')}")
            
            time.sleep(3)
    
    print(f"\n{'='*70}")
    print(f"训练完成!")
    print(f"总任务数: {total_tasks}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
