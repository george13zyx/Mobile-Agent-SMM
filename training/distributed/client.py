"""
训练客户端 - 在有 Android 设备的机器上运行

职责:
1. 连接 Android 设备
2. 执行任务收集轨迹
3. 发送轨迹到训练服务器
4. 定期触发模型更新

运行:
    python training_client.py --server_url http://server_ip:8000 --adb_path /path/to/adb
"""

import os
import sys
import argparse
import requests
import json
import time
from typing import Dict, List, Any
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.config import create_training_config
from training.adapters import MobileV3Adapter

# 导入 AndroidController
mobile_v3_path = os.path.join(project_root, 'mobile_v3')
sys.path.insert(0, mobile_v3_path)
from utils.android_controller import AndroidController


class TrainingClient:
    """训练客户端"""
    
    def __init__(self, server_url: str, adb_path: str):
        self.server_url = server_url.rstrip('/')
        self.adb_path = adb_path
        self.adapter = None
        self.session = requests.Session()
        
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
    
    def initialize_adapter(self, vllm_wrapper):
        """初始化 adapter"""
        controller = AndroidController(self.adb_path)
        self.adapter = MobileV3Adapter(
            controller=controller,
            vllm_wrapper=vllm_wrapper,
            log_path="./logs/client_training",
            coor_type="abs",
            if_notetaker=False
        )
        print("✓ Adapter 初始化完成")
    
    def execute_task(self, task: str, max_steps: int = 15) -> Dict[str, Any]:
        """
        执行单个任务并收集轨迹
        
        Returns:
            trajectory: 轨迹数据
        """
        print(f"\n{'='*70}")
        print(f"执行任务: {task}")
        print(f"{'='*70}")
        
        # 重置环境
        state = self.adapter.reset(task)
        
        trajectory = {
            'task': task,
            'steps': [],
            'start_time': datetime.now().isoformat()
        }
        
        # 执行任务
        for step in range(max_steps):
            print(f"\n  Step {step + 1}:")
            
            # 执行动作 (推理模式,不计算 log_probs)
            result = self.adapter.step(task, state, return_log_probs=False)
            
            # 计算奖励
            if 'reward' in result:
                reward = result['reward']
            else:
                if result.get('action_outcome') == 'A':
                    reward = 1.0
                elif result.get('action_outcome') == 'B':
                    reward = -0.5
                else:
                    reward = -0.1
            
            # 记录步骤
            step_data = {
                'screenshot_path': result.get('screenshot'),
                'action': result['action'],
                'reward': reward,
                'action_outcome': result.get('action_outcome'),
                'observation': result.get('observation', '')
            }
            trajectory['steps'].append(step_data)
            
            print(f"    动作: {result['action'].get('action')}")
            print(f"    结果: {result.get('action_outcome')}")
            print(f"    奖励: {reward}")
            
            # invalid 立即终止
            if result['action'].get('action') == 'invalid':
                print(f"\n  ⚠️  检测到 invalid 动作,终止任务")
                break
            
            if result['done']:
                print(f"\n  ✓ 任务完成!")
                break
            
            # 更新状态
            state = {
                'screenshot': result.get('screenshot'),
                'width': result.get('width'),
                'height': result.get('height')
            }
        
        trajectory['end_time'] = datetime.now().isoformat()
        trajectory['total_reward'] = sum(s['reward'] for s in trajectory['steps'])
        
        print(f"\n✓ 任务执行完成")
        print(f"  总步数: {len(trajectory['steps'])}")
        print(f"  总奖励: {trajectory['total_reward']:.2f}")
        
        return trajectory
    
    def submit_trajectory(self, trajectory: Dict[str, Any]) -> bool:
        """提交轨迹到服务器"""
        try:
            print(f"\n📤 提交轨迹到服务器...")
            response = self.session.post(
                f"{self.server_url}/submit_trajectory",
                json={'trajectory': trajectory},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            if data['success']:
                print(f"  ✓ 轨迹已提交")
                print(f"    队列位置: {data['queue_position']}")
                return True
            else:
                print(f"  ✗ 提交失败: {data.get('error')}")
                return False
                
        except Exception as e:
            print(f"  ✗ 提交失败: {e}")
            return False
    
    def trigger_model_update(self) -> Dict[str, Any]:
        """触发服务器更新模型"""
        try:
            print(f"\n🔄 触发模型更新...")
            response = self.session.post(
                f"{self.server_url}/update_model",
                timeout=300  # 5 分钟超时
            )
            response.raise_for_status()
            data = response.json()
            
            if data['success']:
                print(f"  ✓ 模型更新成功!")
                print(f"    损失: {data['loss']:.4f}")
                print(f"    处理轨迹数: {data['trajectories_processed']}")
                print(f"    总更新次数: {data['total_updates']}")
            else:
                print(f"  ⚠️  {data.get('message', 'No trajectories to process')}")
            
            return data
            
        except Exception as e:
            print(f"  ✗ 更新失败: {e}")
            return {'success': False, 'error': str(e)}
    
    def get_server_stats(self) -> Dict[str, Any]:
        """获取服务器统计"""
        try:
            response = self.session.get(f"{self.server_url}/stats", timeout=5)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"获取统计失败: {e}")
            return {}
    
    def save_model(self, save_path: str = None) -> bool:
        """保存服务器端的模型"""
        try:
            print(f"\n💾 保存模型...")
            response = self.session.post(
                f"{self.server_url}/save_model",
                json={'save_path': save_path} if save_path else {},
                timeout=60
            )
            response.raise_for_status()
            data = response.json()
            
            if data['success']:
                print(f"  ✓ 模型已保存到: {data['save_path']}")
                return True
            else:
                print(f"  ✗ 保存失败: {data.get('error')}")
                return False
                
        except Exception as e:
            print(f"  ✗ 保存失败: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description="Mobile-Agent-v3 训练客户端")
    parser.add_argument("--server_url", type=str, required=True, help="训练服务器 URL (http://ip:port)")
    parser.add_argument("--adb_path", type=str, required=True, help="ADB 路径")
    parser.add_argument("--api_key", type=str, required=True, help="推理 API key")
    parser.add_argument("--base_url", type=str, required=True, help="推理 API base URL")
    parser.add_argument("--model", type=str, default="gemini-2.0-flash-exp", help="推理模型")
    parser.add_argument("--max_epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--tasks_per_epoch", type=int, default=3, help="每轮任务数")
    parser.add_argument("--update_every", type=int, default=3, help="每 N 个任务后更新模型")
    
    args = parser.parse_args()
    
    print("="*70)
    print("Mobile-Agent-v3 分布式训练客户端")
    print("="*70)
    
    # 创建客户端
    client = TrainingClient(args.server_url, args.adb_path)
    
    # 检查服务器
    if not client.check_server_health():
        print("\n✗ 无法连接到服务器,请检查服务器是否运行")
        return
    
    # 初始化 vLLM wrapper (用于推理)
    from training.adapters.call_mobile_agent_e import GUIOwlWrapper
    vllm_wrapper = GUIOwlWrapper(args.api_key, args.base_url, args.model)
    client.initialize_adapter(vllm_wrapper)
    
    # 任务池
    task_pool = [
        "Open YouTube and search for 'AI tutorials'",
        "Create a note with title 'Meeting Notes'",
        "Check the weather in New York",
        "Set an alarm for 8:00 AM",
        "Search for 'restaurants nearby' in Maps",
    ]
    
    print(f"\n📚 任务池: {len(task_pool)} 个任务")
    print(f"🔄 更新策略: 每 {args.update_every} 个任务后更新模型\n")
    
    # 训练循环
    task_count = 0
    
    for epoch in range(args.max_epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{args.max_epochs}")
        print(f"{'='*70}")
        
        for task_idx, task in enumerate(task_pool[:args.tasks_per_epoch]):
            task_count += 1
            
            # 执行任务
            trajectory = client.execute_task(task, max_steps=15)
            
            # 提交轨迹
            client.submit_trajectory(trajectory)
            
            # 定期更新模型
            if task_count % args.update_every == 0:
                client.trigger_model_update()
                
                # 显示统计
                stats = client.get_server_stats()
                if stats:
                    print(f"\n📊 服务器统计:")
                    print(f"  队列大小: {stats.get('queue_size', 0)}")
                    print(f"  总更新次数: {stats.get('training_stats', {}).get('total_updates', 0)}")
        
        # 每个 epoch 结束后保存模型
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1} 完成")
        print(f"{'='*70}")
        client.save_model(f"./checkpoints/model_epoch_{epoch + 1}")
    
    # 最终保存
    print(f"\n{'='*70}")
    print("训练完成!")
    print(f"{'='*70}")
    client.save_model("./checkpoints/final_model")
    
    # 最终统计
    stats = client.get_server_stats()
    if stats:
        print(f"\n📊 最终统计:")
        print(f"  总轨迹数: {stats.get('training_stats', {}).get('total_trajectories', 0)}")
        print(f"  总更新次数: {stats.get('training_stats', {}).get('total_updates', 0)}")
        print(f"  最后损失: {stats.get('training_stats', {}).get('current_loss', 0):.4f}")


if __name__ == "__main__":
    main()
