"""
训练配置示例集合
根据不同的硬件和需求选择合适的配置
"""

from training.config import create_training_config


# ============================================================================
# 配置1: 高性能并行训练（推荐：4x A100 80GB 或类似）
# ============================================================================

def config_high_performance():
    """高性能配置 - 多卡大显存"""
    return create_training_config(
        # 种群设置
        num_students=8,
        execution_mode='parallel',
        
        # 学生模型 - 使用本地 Qwen2-VL-7B
        model_config={
            'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
            'model_path': '/data/models/qwen2-vl-7b-instruct',  # 本地模型路径
            'torch_dtype': 'bfloat16',
            'device_map': 'balanced',  # 跨多卡平衡
            'trust_remote_code': True,
        },
        
        # 教师模型
        teacher_model='gpt-4',
        api_key='your-openai-api-key',
        
        # 训练参数
        learning_rate=1e-5,
        max_epochs=100,
        tasks_per_epoch=20,
        max_steps=25,
        
        # 损失权重
        lambda_kd=0.5,
        
        device='cuda',
    )


# ============================================================================
# 配置2: 单卡优化训练（推荐：RTX 3090/4090, A6000 24-40GB）
# ============================================================================

def config_single_gpu_optimized():
    """单卡优化配置 - 串行 + 8bit 量化"""
    return create_training_config(
        # 种群设置
        num_students=4,
        execution_mode='sequential',  # 🔑 串行执行
        
        # 串行配置
        sequential_config={
            'clear_cache_after_each': True,
            'unload_model_after_each': True,
            'show_progress': True,
        },
        
        # 学生模型 - 8bit 量化
        model_config={
            'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
            'model_path': '/data/models/qwen2-vl-7b-instruct',
            'load_in_8bit': True,  # 🔑 8bit 量化
            'torch_dtype': 'float16',
            'device_map': 'auto',
            'max_memory': {0: "20GB"},  # 限制显存使用
            'trust_remote_code': True,
        },
        
        # 梯度累积
        gradient_accumulation_steps=2,
        
        # 教师模型
        teacher_model='gpt-4',
        api_key='your-openai-api-key',
        
        # 训练参数
        learning_rate=5e-6,
        max_epochs=50,
        tasks_per_epoch=10,
        max_steps=20,
        
        lambda_kd=0.5,
        device='cuda',
    )


# ============================================================================
# 配置3: 低显存训练（推荐：RTX 3070, RTX 4060 Ti 12-16GB）
# ============================================================================

def config_low_memory():
    """低显存配置 - 串行 + 4bit 量化 + 小模型"""
    return create_training_config(
        # 种群设置
        num_students=2,  # 减少学生数
        execution_mode='sequential',
        
        # 串行配置
        sequential_config={
            'clear_cache_after_each': True,
            'unload_model_after_each': True,
            'show_progress': True,
        },
        
        # 学生模型 - 使用更小的模型 + 4bit 量化
        model_config={
            'model_name': 'Qwen/Qwen2-VL-2B-Instruct',  # 🔑 2B 小模型
            'model_path': None,  # 自动下载
            'load_in_4bit': True,  # 🔑 4bit 量化
            'torch_dtype': 'float16',
            'device_map': 'auto',
            'max_memory': {0: "14GB"},
            'trust_remote_code': True,
        },
        
        # 更多梯度累积
        gradient_accumulation_steps=8,
        
        # 使用更便宜的教师模型
        teacher_model='gpt-3.5-turbo',
        api_key='your-openai-api-key',
        
        # 训练参数 - 降低规模
        learning_rate=1e-6,
        max_epochs=30,
        tasks_per_epoch=5,
        max_steps=10,
        
        # 知识库也减小
        kb_max_size=500,
        kd_batch_size=4,
        
        lambda_kd=0.5,
        device='cuda',
    )


# ============================================================================
# 配置4: 使用 vLLM API 服务（无显存限制）
# ============================================================================

def config_vllm_api():
    """API 模式 - 模型在远程 vLLM 服务上"""
    return create_training_config(
        # 种群设置
        num_students=4,
        execution_mode='api',  # API 模式
        
        # 学生模型 - API 配置
        model_config={
            'type': 'api',
            'api_key': 'your-vllm-api-key',
            'base_url': 'http://your-server-ip:8000/v1',
            'model_name': 'Qwen2-VL-7B-Instruct',
            # API 模式不需要加载模型，无显存限制
        },
        
        # 教师模型
        teacher_model='gpt-4',
        api_key='your-openai-api-key',
        
        # API 模式可以更激进
        learning_rate=1e-5,
        max_epochs=100,
        tasks_per_epoch=20,
        max_steps=25,
        
        lambda_kd=0.5,
        device='cpu',  # API 模式可以用 CPU
    )


# ============================================================================
# 配置5: 使用已有的 Mobile-Agent-v3 实现
# ============================================================================

def config_mobile_agent_v3():
    """使用 android_world_v3 的 Mobile-Agent-v3 实现"""
    return create_training_config(
        # 种群设置
        num_students=4,
        execution_mode='sequential',
        
        # 串行配置
        sequential_config={
            'clear_cache_after_each': True,
            'unload_model_after_each': True,
            'show_progress': True,
        },
        
        # 学生模型 - 使用 Mobile-Agent-v3
        model_config={
            'type': 'mobile_agent_v3',  # 指定类型
            'api_key': 'your-vllm-api-key',
            'base_url': 'http://localhost:8000/v1',
            'model_name': 'Qwen2-VL-7B-Instruct',
            # Mobile-Agent-v3 会使用 vLLM API
        },
        
        # 教师模型
        teacher_model='gpt-4',
        api_key='your-openai-api-key',
        
        # 训练参数
        learning_rate=5e-6,
        max_epochs=50,
        tasks_per_epoch=10,
        
        lambda_kd=0.5,
        device='cuda',
    )


# ============================================================================
# 配置6: 渐进式训练（从探索到利用）
# ============================================================================

def config_progressive_training():
    """
    渐进式训练策略
    返回三个阶段的配置
    """
    base_config = {
        'num_students': 4,
        'execution_mode': 'sequential',
        'sequential_config': {
            'clear_cache_after_each': True,
            'unload_model_after_each': True,
        },
        'model_config': {
            'model_name': 'Qwen/Qwen2-VL-7B-Instruct',
            'load_in_8bit': True,
            'torch_dtype': 'float16',
        },
        'teacher_model': 'gpt-4',
        'api_key': 'your-openai-api-key',
    }
    
    # 阶段1: 探索阶段
    stage1_config = create_training_config(
        **base_config,
        lambda_kd=0.1,  # 低 KD 权重，侧重探索
        learning_rate=3e-5,  # 较高学习率
        max_epochs=30,
        tasks_per_epoch=15,
    )
    
    # 阶段2: 平衡阶段
    stage2_config = create_training_config(
        **base_config,
        lambda_kd=0.5,  # 平衡探索与利用
        learning_rate=1e-5,
        max_epochs=50,
        tasks_per_epoch=10,
    )
    
    # 阶段3: 精调阶段
    stage3_config = create_training_config(
        **base_config,
        lambda_kd=0.9,  # 高 KD 权重，侧重利用
        learning_rate=5e-6,  # 较低学习率
        max_epochs=20,
        tasks_per_epoch=8,
    )
    
    return stage1_config, stage2_config, stage3_config


# ============================================================================
# 配置7: 调试配置（快速测试）
# ============================================================================

def config_debug():
    """调试配置 - 快速测试训练流程"""
    return create_training_config(
        # 最小配置
        num_students=2,
        execution_mode='sequential',
        
        sequential_config={
            'clear_cache_after_each': True,
            'show_progress': True,
        },
        
        # 使用小模型或 mock
        model_config={
            'model_name': 'gpt2',  # 小模型用于测试
            'torch_dtype': 'float32',
        },
        
        # 使用便宜的教师或启发式
        teacher_model=None,  # None 会使用启发式评估
        
        # 最小训练参数
        learning_rate=1e-4,
        max_epochs=2,
        tasks_per_epoch=2,
        max_steps=5,
        
        kb_max_size=10,
        kd_batch_size=2,
        
        lambda_kd=0.5,
        device='cpu',  # 可以用 CPU 测试
    )


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    import torch
    
    # 获取 GPU 显存
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"检测到 GPU 显存: {gpu_memory:.1f} GB")
        
        # 根据显存自动选择配置
        if gpu_memory >= 80:
            print("推荐使用: config_high_performance()")
            config = config_high_performance()
        elif gpu_memory >= 40:
            print("推荐使用: config_high_performance() 或 config_single_gpu_optimized()")
            config = config_single_gpu_optimized()
        elif gpu_memory >= 24:
            print("推荐使用: config_single_gpu_optimized()")
            config = config_single_gpu_optimized()
        else:
            print("推荐使用: config_low_memory()")
            config = config_low_memory()
    else:
        print("未检测到 GPU")
        print("推荐使用: config_vllm_api() 或 config_debug()")
        config = config_debug()
    
    print("\n配置详情:")
    print(f"  - 学生数: {config['num_students']}")
    print(f"  - 执行模式: {config.get('execution_mode', 'parallel')}")
    print(f"  - 模型: {config['model_config']['model_name']}")
    print(f"  - Lambda KD: {config['lambda_kd']}")
    print(f"  - 学习率: {config['learning_rate']}")

