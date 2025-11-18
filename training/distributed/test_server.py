"""
测试训练服务器连接和功能

用法:
    python test_training_server.py --server_url http://192.168.1.100:8000
"""

import argparse
import requests
import json
from datetime import datetime


def test_health(server_url):
    """测试健康检查"""
    print("\n" + "="*70)
    print("测试 1: 健康检查")
    print("="*70)
    
    try:
        response = requests.get(f"{server_url}/health", timeout=5)
        response.raise_for_status()
        data = response.json()
        
        print("✓ 服务器连接成功!")
        print(f"  状态: {data['status']}")
        print(f"  GPU: {data['gpu_info']}")
        print(f"  模型加载: {data['model_loaded']}")
        print(f"  统计: {data['training_stats']}")
        
        return True
    except Exception as e:
        print(f"✗ 连接失败: {e}")
        return False


def test_submit_trajectory(server_url):
    """测试提交轨迹"""
    print("\n" + "="*70)
    print("测试 2: 提交测试轨迹")
    print("="*70)
    
    # 创建测试轨迹
    test_trajectory = {
        'task': 'Test task - Open YouTube',
        'steps': [
            {
                'screenshot_path': './test_screenshot.png',
                'action': {'action': 'tap', 'coordinate': [100, 200]},
                'reward': 1.0,
                'action_outcome': 'A'
            },
            {
                'screenshot_path': './test_screenshot.png',
                'action': {'action': 'input', 'text': 'AI tutorials'},
                'reward': 1.0,
                'action_outcome': 'A'
            }
        ],
        'start_time': datetime.now().isoformat(),
        'end_time': datetime.now().isoformat(),
        'total_reward': 2.0
    }
    
    try:
        response = requests.post(
            f"{server_url}/submit_trajectory",
            json={'trajectory': test_trajectory},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        
        if data['success']:
            print("✓ 轨迹提交成功!")
            print(f"  队列位置: {data['queue_position']}")
            return True
        else:
            print(f"✗ 提交失败: {data.get('error')}")
            return False
            
    except Exception as e:
        print(f"✗ 提交失败: {e}")
        return False


def test_stats(server_url):
    """测试获取统计"""
    print("\n" + "="*70)
    print("测试 3: 获取服务器统计")
    print("="*70)
    
    try:
        response = requests.get(f"{server_url}/stats", timeout=5)
        response.raise_for_status()
        data = response.json()
        
        print("✓ 获取统计成功!")
        print(f"  队列大小: {data.get('queue_size', 0)}")
        print(f"  训练统计: {json.dumps(data.get('training_stats', {}), indent=4)}")
        print(f"  GPU 信息: {data.get('gpu_info')}")
        
        return True
    except Exception as e:
        print(f"✗ 获取失败: {e}")
        return False


def test_update_model(server_url):
    """测试触发模型更新"""
    print("\n" + "="*70)
    print("测试 4: 触发模型更新 (需要队列中有轨迹)")
    print("="*70)
    
    try:
        response = requests.post(
            f"{server_url}/update_model",
            timeout=60
        )
        response.raise_for_status()
        data = response.json()
        
        if data['success']:
            print("✓ 模型更新成功!")
            print(f"  损失: {data.get('loss', 0):.4f}")
            print(f"  处理轨迹数: {data.get('trajectories_processed', 0)}")
            print(f"  总更新次数: {data.get('total_updates', 0)}")
            return True
        else:
            print(f"⚠️  {data.get('message', 'No trajectories to process')}")
            return True  # 队列为空不算错误
            
    except Exception as e:
        print(f"✗ 更新失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="测试训练服务器")
    parser.add_argument("--server_url", type=str, required=True, help="服务器 URL")
    args = parser.parse_args()
    
    server_url = args.server_url.rstrip('/')
    
    print("\n" + "="*70)
    print("Mobile-Agent-v3 训练服务器测试")
    print("="*70)
    print(f"服务器: {server_url}")
    
    # 运行测试
    results = []
    
    # 1. 健康检查
    results.append(("健康检查", test_health(server_url)))
    if not results[-1][1]:
        print("\n✗ 服务器无法连接,停止测试")
        return
    
    # 2. 提交轨迹
    results.append(("提交轨迹", test_submit_trajectory(server_url)))
    
    # 3. 获取统计
    results.append(("获取统计", test_stats(server_url)))
    
    # 4. 触发更新
    results.append(("触发更新", test_update_model(server_url)))
    
    # 总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    for name, success in results:
        status = "✓" if success else "✗"
        print(f"  {status} {name}")
    
    passed = sum(1 for _, s in results if s)
    total = len(results)
    print(f"\n通过: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 所有测试通过! 服务器运行正常。")
    else:
        print("\n⚠️  部分测试失败,请检查服务器日志。")


if __name__ == "__main__":
    main()
