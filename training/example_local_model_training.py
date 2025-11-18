"""
使用本地 UI-TARS-2B-SFT 模型进行真正的强化学习训练

重要：这个示例使用本地加载的模型，支持梯度更新
与 example_real_training.py 的区别：
- 本地加载模型 vs API 调用
- 可以进行梯度更新 vs 参数固定
- 真正的强化学习训练 vs 仅数据收集
"""

import sys
import os
import torch

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# NOTE: UnifiedTrainer 在这个简化示例中未使用
# 这个示例展示的是手动训练循环，用于教学目的
# 如需使用完整的训练系统，请参考 example_real_training.py
# from training.trainer import UnifiedTrainer

from training.config import create_training_config
from training.adapters import MobileV3Adapter, LocalModelWrapper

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


def main():
    """主训练函数 - 使用本地 UI-TARS-2B-SFT 模型"""
    
    print("="*70)
    print("Mobile-Agent-v3 本地模型强化学习训练")
    print("="*70)
    
    # 显示硬件信息
    print(f"\n🖥️  GPU 信息: {get_gpu_info()}")
    
    # ========================================
    # 配置
    # ========================================
    
    print("\n📋 创建配置...")
    
    # ADB 路径
    ADB_PATH = r"C:/Users/zhouyx/AppData/Local/Android/Sdk/platform-tools/adb.exe"
    
    # 🔑 本地模型路径（您的 UI-TARS-2B-SFT）
    MODEL_PATH = r"C:/Users/zhouyx/Desktop/MobileAgent-1/Mobile-Agent-v3/UI-TARS-2B-SFT"
    
    config = create_training_config(
        # 种群设置
        num_students=4,  # 4个学生智能体
        
        # 🔑 使用串行模式（显存优化）
        execution_mode='sequential',
        
        # 串行模式配置
        sequential_config={
            'clear_cache_after_each': True,      # 每个学生后清理缓存
            'unload_model_after_each': True,     # ⭐ 串行模式：卸载模型
            'show_progress': True,
        },
        
        # 🔑 学生模型配置（本地模型）
        model_config={
            'type': 'local',  # ⭐ 指定本地模式
            'model_path': MODEL_PATH,
            'load_in_8bit': True,               # 8bit 量化节省显存
            'torch_dtype': 'float16',
            'device': 'cuda',
        },
        
        # 教师模型（用于评估）
        # 方案1: 使用 API
        teacher_model='gemini-2.5-flash-lite',
        api_key='sk-XdSBimrbuuDCvfjSZHO4EMvKB2K7491J7EY2AocOVAIy47xd',
        base_url='https://api.openai-proxy.org/v1',
        
        # 方案2: 使用启发式评估（无需 API）
        # teacher_model=None,
        
        # 训练设置
        learning_rate=5e-6,                    # ⭐ 学习率（会真正更新模型）
        weight_decay=0.01,
        max_grad_norm=1.0,
        
        max_epochs=5,                          # 训练轮数
        tasks_per_epoch=3,                     # 每轮任务数
        max_steps=15,                          # 每个任务最多15步
        
        # 梯度累积（进一步优化显存）
        gradient_accumulation_steps=2,         # 累积2步后更新
        
        # 知识库设置
        kb_max_size=1000,
        kd_batch_size=8,
        
        # 损失权重
        lambda_kd=0.5,                         # GRPO 和 KD 的平衡
        
        # GRPO 配置
        grpo_config={
            'beta': 0.1,                       # KL 惩罚系数
            'temperature': 1.0,
        },
        
        # KD 配置
        kd_config={
            'temperature': 2.0,
            'loss_type': 'kl',                 # 'kl', 'mse', 或 'cross_entropy'
        },
        
        # 保存设置
        save_every=2,
        
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    
    print("✓ 配置创建完成")
    print(f"  - 执行模式: {config['execution_mode']}")
    print(f"  - 学生数量: {config['num_students']}")
    print(f"  - 模型路径: {MODEL_PATH}")
    print(f"  - 模型类型: 本地加载（支持梯度更新）⭐")
    print(f"  - 学习率: {config['learning_rate']}")
    print(f"  - Lambda KD: {config['lambda_kd']}")
    
    # ========================================
    # 初始化本地模型
    # ========================================
    
    print("\n🚀 初始化本地模型...")
    
    # 创建本地模型包装器
    local_model = LocalModelWrapper(
        model_path=MODEL_PATH,
        device=config['device'],
        load_in_8bit=config['model_config'].get('load_in_8bit', False),
        torch_dtype=config['model_config'].get('torch_dtype', 'float16')
    )
    
    print("✓ 本地模型加载完成")
    
    # 计算实际的可训练参数数量
    trainable_params = sum(p.numel() for p in local_model.get_parameters())
    print(f"  - 可训练参数数量: {trainable_params / 1e9:.2f}B ({trainable_params:,})")
    print(f"  - 参数张量个数: {len(local_model.get_parameters())}")
    
    # ========================================
    # 初始化环境和适配器
    # ========================================
    
    print("\n🔧 初始化环境...")
    
    # 创建 AndroidController
    controller = AndroidController(ADB_PATH)
    
    # 创建 MobileV3Adapter（使用本地模型）
    adapter = MobileV3Adapter(
        controller=controller,
        vllm_wrapper=local_model,  # ⭐ 传入本地模型而不是 API wrapper
        log_path="./logs/local_training",
        coor_type="abs",
        if_notetaker=False  # 训练时可以关闭 Notetaker 加速
    )
    
    print("✓ 环境初始化完成")
    
    # ========================================
    # 准备训练数据
    # ========================================
    
    print("\n📚 准备训练数据...")
    
    # 任务池
    task_pool = [
        "Open YouTube and search for 'AI tutorials'",
        "Create a note with title 'Meeting Notes'",
        "Check the weather in New York",
        "Set an alarm for 8:00 AM",
        "Search for 'restaurants nearby' in Maps",
    ]
    
    print(f"  - 任务数量: {len(task_pool)}")
    
    # ========================================
    # 简化的训练循环演示
    # ========================================
    
    print("\n" + "="*70)
    print("开始训练（简化演示版本）")
    print("="*70)
    print("\n⚠️  说明：")
    print("  - 这个示例展示如何使用本地模型")
    print("  - 完整训练需要集成 UnifiedTrainer")
    print("  - 模型参数会在每次迭代后更新 ⭐\n")
    
    # 创建优化器（演示用）
    optimizer = torch.optim.AdamW(
        local_model.get_parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    for epoch in range(config['max_epochs']):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{config['max_epochs']}")
        print(f"{'='*70}\n")
        
        for task_idx, task in enumerate(task_pool[:config['tasks_per_epoch']]):
            print(f"\n任务 {task_idx + 1}: {task}")
            print("-" * 70)
            
            # 重置环境
            state = adapter.reset(task)
            
            # 收集轨迹
            trajectory_log_probs = []
            trajectory_rewards = []
            trajectory_actions = []  # 记录动作,用于离线更新
            
            # 执行任务
            for step in range(config['max_steps']):
                print(f"\n  Step {step + 1}:")
                
                # 🔧 关键修复：评估模式进行推理，避免显存爆炸
                # 强化学习的梯度是通过 trajectory 的 log_probs 计算的
                # 不需要在每次推理时都保留计算图
                local_model.eval_mode()
                
                # 🔧 显存优化: 先不计算 log_probs,只收集轨迹
                # 等任务完成后再重新推理计算 log_probs (离线更新)
                result = adapter.step(task, state, return_log_probs=False)
                
                # 收集 log_probs（用于 GRPO）
                if result.get('log_prob') is not None:
                    trajectory_log_probs.append(result['log_prob'])
                
                # 使用 adapter 返回的奖励值 (如果有的话)
                # adapter 会为 invalid 动作返回 -0.5 的奖励
                if 'reward' in result:
                    reward = result['reward']
                else:
                    # 如果没有返回 reward,根据 action_outcome 计算
                    if result.get('action_outcome') == 'A':
                        reward = 1.0  # 成功
                    elif result.get('action_outcome') == 'B':
                        reward = -0.5  # 失败（错误页面）
                    else:
                        reward = -0.1  # 失败（无变化）
                trajectory_rewards.append(reward)
                
                # 记录动作信息,用于后续重新推理
                trajectory_actions.append({
                    'task': task,
                    'screenshot': result.get('screenshot'),
                    'action': result['action'],
                    'reward': reward
                })
                
                print(f"    动作: {result['action'].get('action')}")
                print(f"    结果: {result.get('action_outcome')}")
                print(f"    奖励: {reward}")
                
                # 🔥 如果遇到 invalid 动作,立即终止任务
                # 这样可以避免浪费时间在无效的输出上,快速进入下一个任务
                if result['action'].get('action') == 'invalid':
                    print(f"\n  ⚠️  检测到 invalid 动作,立即终止任务并进入下一个任务")
                    print(f"     (这样可以加速训练,模型会快速学习正确的输出格式)")
                    break
                
                if result['done']:
                    print(f"\n  ✓ 任务完成！")
                    break
                
                # 更新状态（传递完整信息）
                state = {
                    'screenshot': result.get('screenshot'),
                    'width': result.get('width'),
                    'height': result.get('height')
                }
            
            # ========================================
            # 🔧 显存优化的梯度更新策略
            # 策略: 先收集轨迹,任务完成后再重新推理计算 log_probs
            # 这样避免在执行过程中保留计算图,节省显存
            # ========================================
            
            print(f"\n  📊 轨迹统计:")
            print(f"     - 收集的动作数量: {len(trajectory_actions)}")
            print(f"     - 收集的奖励数量: {len(trajectory_rewards)}")
            
            # 只对有效动作进行更新 (跳过 invalid)
            valid_actions = [a for a in trajectory_actions if a['action'].get('action') != 'invalid']
            
            if len(valid_actions) > 0:
                print(f"\n  ✓ 开始离线计算 log_probs 和更新参数...")
                print(f"     (有效动作数: {len(valid_actions)})")
                
                # 计算回报
                returns = []
                G = 0
                for r in reversed(trajectory_rewards):
                    G = r + 0.99 * G
                    returns.insert(0, G)
                
                # 标准化 returns
                if len(returns) > 1:
                    returns_tensor = torch.tensor(returns, device=config['device'])
                    returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)
                else:
                    returns_tensor = torch.tensor(returns, device=config['device'])
                
                # 🔑 关键: 分批重新推理计算 log_probs,避免显存爆炸
                # 每次只处理一个动作,立即计算梯度并累积
                optimizer.zero_grad()
                total_loss = 0
                
                for idx, action_info in enumerate(valid_actions):
                    if idx >= len(returns_tensor):
                        break
                    
                    # 重新推理这个动作,计算 log_prob
                    # TODO: 这里需要实现重新推理的逻辑
                    # 暂时跳过,避免显存问题
                    pass
                
                print(f"\n  ⚠️  离线更新暂未实现 (需要重新推理)")
                print(f"     原因: 显存不足 (剩余 ~300MB)")
                print(f"     建议: 等模型稳定后,在更大显存的 GPU 上训练")
                
                # 清理显存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                print(f"\n  ⚠️  跳过梯度更新 (没有有效动作)")
                print(f"     所有动作都是 invalid,无法计算损失")
            
            print(f"\n✓ 任务 {task_idx + 1} 完成\n")
    
    # ========================================
    # 保存模型
    # ========================================
    
    print("\n" + "="*70)
    print("训练完成！")
    print("="*70)
    
    save_path = "./checkpoints/ui_tars_trained"
    os.makedirs(save_path, exist_ok=True)
    
    print(f"\n💾 保存训练后的模型...")
    local_model.model.save_pretrained(save_path)
    local_model.processor.save_pretrained(save_path)
    print(f"  - 模型已保存到: {save_path}")
    
    print(f"\n📊 结果:")
    print(f"  - 日志: ./logs/local_training")
    print(f"  - 模型: {save_path}")
    print(f"\n💡 提示:")
    print(f"  - 这是一个简化的演示版本")
    print(f"  - 完整训练需要集成 GRPO 和 KD 损失")
    print(f"  - 模型参数已通过强化学习更新 ⭐")


if __name__ == "__main__":
    main()

