"""
使用真实的 Mobile-Agent-v3 和 Android 模拟器进行训练

这个示例展示如何：
1. 连接 Android Studio 模拟器
2. 使用 mobile_v3/run_mobileagentv3.py 的实际执行流程
3. 进行统一梯度训练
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
from training.adapters import MobileV3Adapter

# 导入 AndroidController
mobile_v3_path = os.path.join(project_root, 'mobile_v3')
sys.path.insert(0, mobile_v3_path)
from utils.android_controller import AndroidController


def get_gpu_info():
    """获取 GPU 信息"""
    if not torch.cuda.is_available():
        return "No GPU available"
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{gpu_name} ({gpu_memory:.1f}GB)"


class RealMobileAgentEnvironment:
    """
    真实的 Mobile-Agent 环境包装器
    使用 MobileV3Adapter 来执行实际的 Mobile-Agent-v3 流程
    """
    
    def __init__(
        self,
        adb_path: str,
        api_key: str,
        base_url: str,
        model: str,
        log_path: str = "./logs/training"
    ):
        """
        Args:
            adb_path: ADB 可执行文件路径
            api_key: vLLM API 密钥
            base_url: vLLM 服务 URL
            model: 模型名称
            log_path: 日志保存路径
        """
        self.adb_path = adb_path
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.log_path = log_path
        
        # 初始化 AndroidController
        self.controller = AndroidController(adb_path)
        
        # 初始化 MobileV3Adapter
        self.adapter = MobileV3Adapter(
            controller=self.controller,
            api_key=api_key,
            base_url=base_url,
            model=model,
            log_path=log_path,
            coor_type="abs",  # 使用绝对坐标
            if_notetaker=False  # 训练时可以关闭 Notetaker 以加速
        )
        
        self.current_task = None
    
    def reset(self, task: str = None):
        """重置环境"""
        if task:
            self.current_task = task
        
        # 使用适配器重置
        state = self.adapter.reset(self.current_task)
        return state
    
    def step(self, action):
        """
        执行一步
        
        注意：这里的 action 参数在训练时由 StudentAgent.step() 提供
        但实际上 MobileV3Adapter 会内部调用 Mobile-Agent-v3 的完整流程
        """
        # 调用适配器的 step 方法
        # adapter.step 会内部执行 Manager -> Executor -> Reflector 的完整流程
        result = self.adapter.step(self.current_task)
        
        # 构造环境返回的标准格式
        next_state = {
            'screenshot': result.get('screenshot'),
            'step': self.adapter.current_step
        }
        
        reward = 1.0 if result.get('success', False) else 0.0
        done = result.get('done', False)
        info = {
            'success': result.get('success', False),
            'action_outcome': result.get('action_outcome'),
            'observation': result.get('observation'),
            'error_description': result.get('error_description', ''),
        }
        
        return next_state, reward, done, info


class StudentAgentWithAdapter:
    """
    学生智能体，使用 MobileV3Adapter
    
    这个类包装了 Mobile-Agent-v3 的完整执行流程
    """
    
    def __init__(self, env: RealMobileAgentEnvironment):
        self.env = env
        self.adapter = env.adapter
    
    def step(self, task: str, state=None):
        """
        执行一步
        
        Args:
            task: 任务描述
            state: 当前状态
            
        Returns:
            包含 action 和 log_prob 的字典
        """
        # 调用适配器执行完整的 Mobile-Agent-v3 流程
        result = self.adapter.step(task, state)
        
        return {
            'action': result['action'],
            'log_prob': result.get('log_prob'),
            'observation': result.get('observation'),
            'success': result.get('success')
        }
    
    def get_parameters(self):
        """获取可训练参数"""
        return self.adapter.get_trainable_parameters()


def main():
    """主训练函数 - 使用真实的 Mobile-Agent-v3 和 Android 模拟器"""
    
    print("="*70)
    print("Mobile-Agent-v3 真实环境训练")
    print("="*70)
    
    # 显示硬件信息
    print(f"\n🖥️  GPU 信息: {get_gpu_info()}")
    
    # ========================================
    # 配置
    # ========================================
    
    print("\n📋 创建配置...")
    
    # ADB 路径（根据您的实际情况修改）
    ADB_PATH = r"C:\Users\zhouyx\AppData\Local\Android\Sdk\platform-tools\adb.exe"
    
    # vLLM API 配置（根据您的实际情况修改）
    API_KEY = "your-api-key"
    BASE_URL = "http://localhost:8000/v1"
    MODEL_NAME = "ByteDance-Seed/UI-TARS-2B-SFT"  # 或您使用的模型
    
    config = create_training_config(
        # 种群设置
        num_students=4,  # 4个学生
        
        # 🔑 使用串行模式（显存优化）
        execution_mode='sequential',
        
        # 串行模式配置
        sequential_config={
            'clear_cache_after_each': True,
            'unload_model_after_each': False,  # 因为使用 API，不需要卸载
            'show_progress': True,
        },
        
        # 学生模型配置（使用 API 模式）
        model_config={
            'type': 'mobile_agent_v3',  # 指定使用 Mobile-Agent-v3
            'api_key': API_KEY,
            'base_url': BASE_URL,
            'model_name': MODEL_NAME,
        },
        
        # 教师模型（使用 GPT-4 或其他模型）
        teacher_model='gpt-4',
        api_key='your-openai-api-key',  # 替换为您的 OpenAI API key
        base_url='https://api.openai.com/v1',
        
        # 训练设置
        learning_rate=5e-6,
        max_epochs=5,  # 真实训练时可以设置更多轮数
        tasks_per_epoch=3,  # 真实环境下，建议少一点任务
        max_steps=15,  # 每个任务最多 15 步
        
        # 知识库设置
        kb_max_size=1000,
        kd_batch_size=8,
        
        # 损失权重
        lambda_kd=0.5,
        
        # 保存设置
        save_every=2,
        
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    
    print("✓ 配置创建完成")
    print(f"  - 执行模式: {config['execution_mode']}")
    print(f"  - 学生数量: {config['num_students']}")
    print(f"  - ADB 路径: {ADB_PATH}")
    print(f"  - 模型: {MODEL_NAME}")
    
    # ========================================
    # 初始化环境和学生
    # ========================================
    
    print("\n🚀 初始化环境和学生...")
    
    # 创建环境（串行模式只需要1个环境，会复用）
    env = RealMobileAgentEnvironment(
        adb_path=ADB_PATH,
        api_key=API_KEY,
        base_url=BASE_URL,
        model=MODEL_NAME,
        log_path="./logs/training"
    )
    
    print("✓ 环境初始化完成")
    print(f"  - Android 设备已连接")
    
    # ========================================
    # 自定义训练循环（不使用 UnifiedTrainer）
    # ========================================
    
    # 注意：由于 MobileV3Adapter 已经实现了完整的执行流程，
    # 我们这里使用一个简化的训练循环来演示
    
    print("\n📚 准备训练数据...")
    
    # 任务池（根据您的需求修改）
    task_pool = [
        "Open YouTube and search for 'AI tutorials'",
        "Create a note with title 'Meeting Notes'",
        "Check the weather in New York",
    ]
    
    print(f"  - 任务数量: {len(task_pool)}")
    
    # ========================================
    # 简化的训练循环
    # ========================================
    
    print("\n" + "="*70)
    print("开始训练（简化版本 - 数据收集）")
    print("="*70)
    print("\n⚠️  注意：这是一个简化的演示版本")
    print("完整的训练需要集成 GRPO 和 KD 损失\n")
    
    for epoch in range(config['max_epochs']):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{config['max_epochs']}")
        print(f"{'='*70}\n")
        
        for task_idx, task in enumerate(task_pool[:config['tasks_per_epoch']]):
            print(f"\n任务 {task_idx + 1}: {task}")
            print("-" * 70)
            
            # 重置环境
            state = env.reset(task)
            
            # 执行任务（最多 max_steps 步）
            for step in range(config['max_steps']):
                print(f"\n  Step {step + 1}:")
                
                # 学生执行（这会调用完整的 Mobile-Agent-v3 流程）
                result = env.adapter.step(task, state)
                
                # 检查是否完成
                if result['done']:
                    print(f"  ✓ 任务完成！成功: {result.get('success')}")
                    break
                
                # 更新状态
                state = {
                    'screenshot': result.get('screenshot'),
                    'step': step + 1
                }
            
            print(f"\n✓ 任务 {task_idx + 1} 完成")
    
    # ========================================
    # 训练完成
    # ========================================
    
    print("\n" + "="*70)
    print("训练完成！")
    print("="*70)
    print(f"\n📊 结果:")
    print(f"  - 日志保存在: ./logs/training")
    print(f"\n💡 提示:")
    print(f"  - 这是一个简化的演示版本")
    print(f"  - 完整训练需要集成 UnifiedTrainer")
    print(f"  - 需要实现 GRPO 和 KD 损失的梯度反传")


if __name__ == "__main__":
    main()

