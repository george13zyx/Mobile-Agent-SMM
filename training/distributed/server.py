"""
训练服务器 - 在显存充足的机器上运行

职责:
1. 加载和管理模型
2. 接收轨迹数据
3. 计算 log_probs 和梯度
4. 更新模型参数
5. 提供模型下载接口

运行:
    python training_server.py --port 8000 --model_path /path/to/model
"""

import os
import sys
import argparse
import torch
import json
from typing import List, Dict, Any
from flask import Flask, request, jsonify, send_file
from datetime import datetime
import threading
import queue

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.adapters import LocalModelWrapper
from training.config import create_training_config


app = Flask(__name__)

# 全局变量
model_wrapper = None
optimizer = None
training_queue = queue.Queue()
model_lock = threading.Lock()
training_stats = {
    'total_updates': 0,
    'total_trajectories': 0,
    'last_update_time': None,
    'current_loss': 0.0
}


def get_gpu_info():
    """获取 GPU 信息"""
    if not torch.cuda.is_available():
        return "No GPU available"
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    allocated = torch.cuda.memory_allocated(0) / 1e9
    return f"{gpu_name} ({gpu_memory:.1f}GB, Used: {allocated:.1f}GB)"


def initialize_model(model_path: str, device: str, load_in_8bit: bool = True):
    """初始化模型"""
    global model_wrapper, optimizer
    
    print(f"\n{'='*70}")
    print("初始化训练服务器")
    print(f"{'='*70}")
    print(f"GPU: {get_gpu_info()}")
    print(f"模型路径: {model_path}")
    print(f"8bit 量化: {load_in_8bit}")
    
    # 加载模型
    model_wrapper = LocalModelWrapper(
        model_path=model_path,
        device=device,
        load_in_8bit=load_in_8bit,
        torch_dtype='float16'
    )
    
    # 创建优化器
    optimizer = torch.optim.AdamW(
        model_wrapper.get_parameters(),
        lr=5e-6,
        weight_decay=0.01
    )
    
    trainable_params = sum(p.numel() for p in model_wrapper.get_parameters())
    print(f"可训练参数: {trainable_params / 1e9:.2f}B ({trainable_params:,})")
    print(f"{'='*70}\n")


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'gpu_info': get_gpu_info(),
        'model_loaded': model_wrapper is not None,
        'training_stats': training_stats
    })


@app.route('/get_action', methods=['POST'])
def get_action():
    """
    实时推理端点 - 获取动作
    
    Request body:
    {
        "task": "Open YouTube",
        "screenshot": "base64_encoded_image",
        "history": [...]  # 可选
    }
    
    Response:
    {
        "action": {
            "action": "tap",
            "coordinate": [x, y],
            "thought": "..."
        },
        "success": true
    }
    """
    try:
        data = request.json
        task = data['task']
        screenshot_b64 = data['screenshot']
        history = data.get('history', [])
        
        with model_lock:
            if model_wrapper is None:
                return jsonify({
                    'success': False,
                    'error': 'Model not initialized'
                }), 500
            
            # 解码截图
            import base64
            from io import BytesIO
            from PIL import Image
            
            image_data = base64.b64decode(screenshot_b64)
            image = Image.open(BytesIO(image_data)).convert('RGB')
            
            # 使用 UI-TARS 推理 (Manager + Executor + Reflector)
            result = model_wrapper.inference(
                image, 
                task, 
                return_log_probs=False  # 推理不需要 log_probs
            )
            
            return jsonify({
                'action': result.get('action', {}),
                'thought': result.get('thought', ''),
                'success': True
            })
        
    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/record_step', methods=['POST'])
def record_step():
    """
    记录步骤到训练队列
    
    Request body:
    {
        "task": "Open YouTube",
        "screenshot": "base64_encoded_image",
        "action": {"action": "tap", "coordinate": [x, y]},
        "reward": 1.0,
        "outcome": "A"
    }
    
    Response:
    {
        "success": true,
        "queue_size": 15
    }
    """
    try:
        data = request.json
        
        # 添加到训练队列
        training_queue.put({
            'task': data['task'],
            'screenshot': data['screenshot'],
            'action': data['action'],
            'reward': data['reward'],
            'outcome': data.get('outcome', 'C')
        })
        
        return jsonify({
            'success': True,
            'queue_size': training_queue.qsize(),
            'message': 'Step recorded for training'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/compute_log_probs', methods=['POST'])
def compute_log_probs_endpoint():
    """
    计算单个动作的 log_prob
    
    Request body:
    {
        "task": "任务描述",
        "screenshot_path": "截图路径或 base64",
        "action": {"action": "click", "coordinate": [100, 200]}
    }
    
    Response:
    {
        "log_prob": 0.123,
        "success": true
    }
    """
    try:
        data = request.json
        task = data['task']
        screenshot_path = data['screenshot_path']
        action = data['action']
        
        # 计算 log_prob
        from PIL import Image
        
        with model_lock:
            if model_wrapper is None:
                return jsonify({
                    'success': False,
                    'error': 'Model not initialized'
                }), 500
            
            # 加载截图
            image = Image.open(screenshot_path).convert('RGB')
            
            # 使用 LocalModelWrapper 推理并计算 log_prob
            # 注意: 需要获取生成文本的 log_prob
            result = model_wrapper.inference(
                image, task, return_log_probs=True
            )
            
            # 提取 log_prob
            log_prob = result.get('log_prob', 0.0)
            
            return jsonify({
                'log_prob': log_prob,
                'success': True
            })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/submit_trajectory', methods=['POST'])
def submit_trajectory():
    """
    提交一条完整轨迹用于训练
    
    Request body:
    {
        "trajectory": {
            "task": "任务描述",
            "steps": [
                {
                    "screenshot_path": "...",
                    "action": {...},
                    "reward": 1.0
                },
                ...
            ]
        }
    }
    
    Response:
    {
        "success": true,
        "queue_position": 3
    }
    """
    try:
        data = request.json
        trajectory = data['trajectory']
        
        # 添加到训练队列
        training_queue.put(trajectory)
        training_stats['total_trajectories'] += 1
        
        return jsonify({
            'success': True,
            'queue_position': training_queue.qsize(),
            'message': 'Trajectory added to training queue'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/update_model', methods=['POST'])
def update_model():
    """
    使用队列中的轨迹更新模型
    
    Response:
    {
        "success": true,
        "loss": 0.123,
        "trajectories_processed": 5
    }
    """
    try:
        with model_lock:
            # 收集队列中的所有轨迹
            trajectories = []
            while not training_queue.empty():
                trajectories.append(training_queue.get())
            
            if len(trajectories) == 0:
                return jsonify({
                    'success': False,
                    'message': 'No trajectories in queue'
                })
            
            print(f"\n{'='*70}")
            print(f"开始训练: {len(trajectories)} 条轨迹")
            print(f"{'='*70}")
            
            # 计算损失和更新
            total_loss = 0.0
            optimizer.zero_grad()
            
            for traj_idx, trajectory in enumerate(trajectories):
                print(f"\n轨迹 {traj_idx + 1}/{len(trajectories)}: {trajectory['task']}")
                
                steps = trajectory['steps']
                rewards = [step['reward'] for step in steps]
                
                # 计算回报
                returns = []
                G = 0
                for r in reversed(rewards):
                    G = r + 0.99 * G
                    returns.insert(0, G)
                
                # 标准化
                if len(returns) > 1:
                    returns_tensor = torch.tensor(returns, device=model_wrapper.device)
                    returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)
                else:
                    returns_tensor = torch.tensor(returns, device=model_wrapper.device)
                
                print(f"  步数: {len(steps)}, 平均回报: {sum(returns)/len(returns):.2f}")
                
                # 重新推理计算 log_probs 和损失
                from PIL import Image
                trajectory_loss = 0.0
                
                for step_idx, step in enumerate(steps):
                    try:
                        # 加载截图
                        screenshot_path = step['screenshot_path']
                        if not os.path.exists(screenshot_path):
                            print(f"    ⚠️  截图不存在: {screenshot_path}")
                            continue
                        
                        image = Image.open(screenshot_path).convert('RGB')
                        
                        # 使用 LocalModelWrapper 重新推理获取 log_prob
                        result = model_wrapper.inference(
                            image, 
                            trajectory['task'], 
                            return_log_probs=True
                        )
                        
                        log_prob = result.get('log_prob', 0.0)
                        
                        # REINFORCE loss: -log_prob * return
                        step_loss = -log_prob * returns_tensor[step_idx]
                        trajectory_loss += step_loss
                        
                    except Exception as e:
                        print(f"    ⚠️  步骤 {step_idx} 计算失败: {e}")
                        continue
                
                # 累积损失
                if trajectory_loss != 0.0:
                    total_loss += trajectory_loss
                    print(f"  轨迹损失: {trajectory_loss.item():.4f}")
            
            # 梯度更新
            if total_loss > 0:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model_wrapper.get_parameters(), 1.0)
                optimizer.step()
                
                training_stats['total_updates'] += 1
                training_stats['last_update_time'] = datetime.now().isoformat()
                training_stats['current_loss'] = total_loss.item()
                
                print(f"\n✅ 模型已更新!")
                print(f"   损失: {total_loss.item():.4f}")
                print(f"   总更新次数: {training_stats['total_updates']}")
                print(f"{'='*70}\n")
            
            # 清理显存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return jsonify({
                'success': True,
                'loss': total_loss.item() if total_loss > 0 else 0.0,
                'trajectories_processed': len(trajectories),
                'total_updates': training_stats['total_updates']
            })
            
    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/save_model', methods=['POST'])
def save_model():
    """
    保存当前模型
    
    Request body:
    {
        "save_path": "/path/to/save"
    }
    """
    try:
        data = request.json
        save_path = data.get('save_path', './checkpoints/trained_model')
        
        with model_lock:
            os.makedirs(save_path, exist_ok=True)
            model_wrapper.model.save_pretrained(save_path)
            model_wrapper.processor.save_pretrained(save_path)
            
            print(f"\n✅ 模型已保存到: {save_path}")
        
        return jsonify({
            'success': True,
            'save_path': save_path
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/download_model', methods=['GET'])
def download_model():
    """下载训练后的模型 (TODO: 实现压缩和传输)"""
    return jsonify({
        'success': False,
        'message': 'Not implemented yet. Use /save_model and manually transfer files.'
    })


@app.route('/stats', methods=['GET'])
def get_stats():
    """获取训练统计"""
    return jsonify({
        'training_stats': training_stats,
        'queue_size': training_queue.qsize(),
        'gpu_info': get_gpu_info()
    })


def training_worker(batch_size=8, update_interval=60):
    """
    后台训练线程
    
    自动处理 training_queue 中的数据:
    1. 当队列大小 >= batch_size 时触发训练
    2. 或者每隔 update_interval 秒检查一次
    3. 使用 REINFORCE 算法更新模型
    4. 更新后的参数立即生效于下一次推理
    """
    import time
    import base64
    from io import BytesIO
    from PIL import Image
    
    print("\n🔄 后台训练线程已启动")
    print(f"   批次大小: {batch_size}")
    print(f"   更新间隔: {update_interval} 秒\n")
    
    while True:
        try:
            time.sleep(update_interval)
            
            queue_size = training_queue.qsize()
            if queue_size < batch_size:
                continue
            
            print(f"\n{'='*70}")
            print(f"🔄 开始训练批次 (队列大小: {queue_size})")
            print(f"{'='*70}")
            
            # 从队列中取出 batch
            batch = []
            for _ in range(min(batch_size, queue_size)):
                batch.append(training_queue.get())
            
            with model_lock:
                if model_wrapper is None:
                    print("⚠️  模型未初始化,跳过训练")
                    continue
                
                optimizer.zero_grad()
                total_loss = 0.0
                
                for idx, step_data in enumerate(batch):
                    try:
                        # 解码截图
                        image_data = base64.b64decode(step_data['screenshot'])
                        image = Image.open(BytesIO(image_data)).convert('RGB')
                        
                        # 重新推理以获取 log_prob
                        result = model_wrapper.inference(
                            image,
                            step_data['task'],
                            return_log_probs=True
                        )
                        
                        log_prob = result.get('log_prob', None)
                        if log_prob is None:
                            print(f"⚠️  步骤 {idx+1} 未返回 log_prob")
                            continue
                        
                        # REINFORCE 损失: -log_prob * reward
                        reward = step_data['reward']
                        loss = -log_prob * reward
                        total_loss += loss
                        
                        print(f"  步骤 {idx+1}/{len(batch)}: "
                              f"reward={reward:.2f}, log_prob={log_prob:.4f}, "
                              f"loss={loss.item():.4f}")
                        
                    except Exception as e:
                        print(f"⚠️  步骤 {idx+1} 处理失败: {e}")
                        continue
                
                # 梯度更新
                if total_loss != 0.0:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model_wrapper.get_parameters(), 1.0
                    )
                    optimizer.step()
                    
                    training_stats['total_updates'] += 1
                    training_stats['last_update_time'] = datetime.now().isoformat()
                    training_stats['current_loss'] = total_loss.item()
                    
                    print(f"\n✅ 模型已更新!")
                    print(f"   损失: {total_loss.item():.4f}")
                    print(f"   总更新次数: {training_stats['total_updates']}")
                    print(f"   剩余队列: {training_queue.qsize()}")
                    print(f"{'='*70}\n")
                else:
                    print(f"\n⚠️  批次损失为0,跳过更新\n")
                
                # 清理显存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
        except Exception as e:
            import traceback
            print(f"\n❌ 训练线程错误: {e}")
            print(traceback.format_exc())
            time.sleep(10)  # 错误后等待一段时间


def main():
    parser = argparse.ArgumentParser(description="Mobile-Agent-v3 训练服务器")
    parser.add_argument("--port", type=int, default=8000, help="服务器端口")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务器地址")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--device", type=str, default="cuda", help="设备 (cuda/cpu)")
    parser.add_argument("--load_in_8bit", type=bool, default=True, help="使用 8bit 量化")
    parser.add_argument("--batch_size", type=int, default=8, help="训练批次大小")
    parser.add_argument("--update_interval", type=int, default=60, help="训练检查间隔(秒)")
    
    args = parser.parse_args()
    
    # 初始化模型
    initialize_model(args.model_path, args.device, args.load_in_8bit)
    
    # 启动后台训练线程
    import threading
    training_thread = threading.Thread(
        target=training_worker,
        args=(args.batch_size, args.update_interval),
        daemon=True
    )
    training_thread.start()
    
    # 启动服务器
    print(f"\n🚀 训练服务器启动在 http://{args.host}:{args.port}")
    print(f"   健康检查: http://{args.host}:{args.port}/health")
    print(f"   实时推理: http://{args.host}:{args.port}/get_action")
    print(f"   记录步骤: http://{args.host}:{args.port}/record_step")
    print(f"   训练统计: http://{args.host}:{args.port}/stats\n")
    
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
