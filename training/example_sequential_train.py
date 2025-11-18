"""
Example: Memory-Efficient Sequential Training
适用于显存受限的情况（例如单卡 24GB 以下）
"""

import sys
import os
import torch

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.trainer import UnifiedTrainer
from training.config import create_training_config


def get_gpu_info():
    """获取 GPU 信息"""
    if not torch.cuda.is_available():
        return "No GPU available"
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{gpu_name} ({gpu_memory:.1f}GB)"


def create_mock_environment():
    """创建模拟环境用于测试"""
    class MockEnv:
        def __init__(self):
            self.step_count = 0
            self.max_steps = 10
        
        def reset(self):
            self.step_count = 0
            return {
                'screen': 'mock_screen',
                'ui_elements': ['button1', 'button2'],
                'state': 'initial'
            }
        
        def step(self, action):
            self.step_count += 1
            
            next_state = {
                'screen': f'mock_screen_step_{self.step_count}',
                'ui_elements': ['button1', 'button2'],
                'state': f'step_{self.step_count}'
            }
            
            reward = 0.1
            done = self.step_count >= self.max_steps or action.get('action') == 'done'
            info = {'success': done and self.step_count <= 5}
            
            return next_state, reward, done, info
    
    return MockEnv()


def main():
    """主训练函数 - 串行执行模式示例"""
    
    print("="*70)
    print("Mobile-Agent-v3 串行训练示例")
    print("="*70)
    
    # 显示硬件信息
    print(f"\n🖥️  GPU 信息: {get_gpu_info()}")
    
    # ========================================
    # 配置：串行执行模式（显存优化）
    # ========================================
    
    print("\n📋 创建配置...")
    
    config = create_training_config(
        # 种群设置
        num_students=4,  # 4个学生，但会串行执行
        
        # 🔑 关键配置：启用串行模式
        execution_mode='sequential',  # 'parallel' 或 'sequential'
        
        # 串行模式配置
        sequential_config={
            'clear_cache_after_each': True,      # 每个学生执行后清理缓存
            'unload_model_after_each': True,     # 每个学生执行后卸载模型
            'show_progress': True,                # 显示进度条
            'gpu_utilization': 0.9,               # 目标 GPU 利用率
        },
        
        # 学生模型配置（显存优化）
        model_config={
            'model_name': 'ByteDance-Seed/UI-TARS-2B-SFT',
            'model_path': 'C:\Users\zhouyx\Desktop\MobileAgent-1\Mobile-Agent-v3\UI-TARS-2B-SFT',  # 如果有本地模型，设置路径
            'load_in_8bit': True,              # 使用 8bit 量化
            'torch_dtype': 'float16',
            'device_map': 'auto',
            'max_memory': {0: "20GB"},         # 限制最大显存使用
            
            # 方案1: 使用本地模型 + 量化
            # 'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
            # 'model_path': None,  # 如果有本地模型，设置路径
            # 'load_in_8bit': True,              # 使用 8bit 量化
            # 'torch_dtype': 'float16',
            # 'device_map': 'auto',
            # 'max_memory': {0: "20GB"},         # 限制最大显存使用
            
            # 方案2: 使用 API 服务（vLLM）- 无显存限制
            # 'type': 'api',
            # 'api_key': 'your-vllm-api-key',
            # 'base_url': 'http://localhost:8000/v1',
            # 'model_name': 'Qwen2-VL-7B-Instruct',
        },
        
        # 梯度累积（进一步优化显存）
        gradient_accumulation_steps=2,  # 累积2步后更新
        
        # 教师模型（使用 API 避免加载额外模型）
        teacher_model='gpt-4',
        api_key='your-openai-api-key',  # 替换为您的 API key
        base_url='https://api.openai.com/v1',
        
        # 知识库设置
        kb_max_size=1000,
        kd_batch_size=8,  # 减小批量大小
        
        # 损失权重
        lambda_kd=0.5,
        
        # 训练设置
        learning_rate=5e-6,
        weight_decay=0.01,
        max_grad_norm=1.0,
        max_epochs=10,  # 示例用较少轮数
        tasks_per_epoch=5,
        max_steps=15,  # 减少最大步数
        
        # 保存设置
        save_every=5,
        
        # 设备
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    
    print("✓ 配置创建完成")
    print(f"  - 执行模式: {config['execution_mode']}")
    print(f"  - 学生数量: {config['num_students']}")
    print(f"  - 模型: {config['model_config']['model_name']}")
    print(f"  - 量化: {'8bit' if config['model_config'].get('load_in_8bit') else 'FP16'}")
    print(f"  - 梯度累积: {config['gradient_accumulation_steps']} 步")
    
    # ========================================
    # 初始化训练器
    # ========================================
    
    print("\n🚀 初始化训练器...")
    
    trainer = UnifiedTrainer(
        config=config,
        save_dir='./checkpoints_sequential',
        log_dir='./logs_sequential'
    )
    
    print("✓ 训练器初始化完成")
    
    # ========================================
    # 准备任务池和环境
    # ========================================
    
    print("\n📚 准备训练数据...")
    
    # 任务池
    task_pool = [
        "Open YouTube and search for 'AI tutorials'",
        "Create a note with title 'Meeting Notes'",
        "Check the weather in New York",
        "Set an alarm for 8:00 AM",
        "Search for 'restaurants nearby' in Maps",
        "Send a message 'Hello' to contact John",
        "Take a screenshot and save it",
        "Open Settings and toggle WiFi",
        "Search for 'stock price' in browser",
        "Create a calendar event for tomorrow at 2 PM"
    ]
    
    print(f"  - 任务数量: {len(task_pool)}")
    
    # 环境池（串行模式只需1个环境，会复用）
    # 在实际使用中，这里应该是真实的 Android 环境
    env_pool = [create_mock_environment()]
    
    print(f"  - 环境数量: {len(env_pool)} (串行模式会复用)")
    
    # ========================================
    # 开始训练
    # ========================================
    
    print("\n" + "="*70)
    print("开始训练")
    print("="*70)
    print(f"\n预计训练时间: ~{config['max_epochs'] * config['tasks_per_epoch'] * 2} 分钟")
    print("(串行模式比并行模式慢 4 倍，但显存占用大幅减少)\n")
    
    try:
        trainer.train(
            task_pool=task_pool,
            env_pool=env_pool,
            num_epochs=config['max_epochs'],
            tasks_per_epoch=config['tasks_per_epoch']
        )
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        trainer._save_checkpoint(trainer.epoch, final=True)
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        trainer._save_checkpoint(trainer.epoch, final=False)
    
    # ========================================
    # 训练完成
    # ========================================
    
    print("\n" + "="*70)
    print("训练完成！")
    print("="*70)
    print(f"\n📊 结果:")
    print(f"  - 检查点保存在: {trainer.save_dir}")
    print(f"  - 日志保存在: {trainer.log_dir}")
    print(f"\n💡 查看训练日志:")
    print(f"  tensorboard --logdir={trainer.log_dir}")


if __name__ == "__main__":
    main()

