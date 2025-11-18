"""
Configuration utilities for training
"""

from typing import Dict, Any


def get_default_config() -> Dict[str, Any]:
    """Get default training configuration"""
    return {
        # Population settings
        'num_students': 4,  # k students in the population
        
        # Execution mode: 'parallel', 'sequential', or 'mixed'
        'execution_mode': 'parallel',  # parallel: all students at once, sequential: one by one
        
        # Sequential execution config (for memory-limited training)
        'sequential_config': {
            'clear_cache_after_each': True,      # Clear CUDA cache after each student
            'unload_model_after_each': True,     # Unload model after each student
            'show_progress': True,                # Show progress for each student
            'gpu_utilization': 0.9,               # Target GPU utilization
        },
        
        # Mixed execution config
        'mixed_config': {
            'parallel_groups': 2,                 # Number of students to run in parallel
            'clear_cache_between_groups': True,  # Clear cache between groups
        },
        
        # Gradient accumulation (useful for small batch sizes)
        'gradient_accumulation_steps': 1,        # Accumulate gradients over N steps
        
        # Model settings
        'model_config': {
            'model_name': 'gpt2',  # Base model (can be any HuggingFace model)
            'model_path': None,    # Local model path (optional)
            'vocab_size': 50257,
            'action_dim': 512,
            # Memory optimization
            'load_in_8bit': False,               # Use 8-bit quantization
            'load_in_4bit': False,               # Use 4-bit quantization
            'torch_dtype': 'float32',            # 'float32', 'float16', or 'bfloat16'
            'device_map': 'auto',                # Device mapping strategy
            'max_memory': None,                  # e.g., {0: "20GB", "cpu": "30GB"}
            'offload_folder': None,              # Folder for offloading to CPU
        },
        
        # Teacher settings
        'teacher_model': 'gpt-4',
        'api_key': '',  # Set your API key
        'base_url': '',  # Set your base URL if needed
        'curator_confidence': 0.7,
        'curator_top_k': 3,
        
        # Knowledge Base settings
        'kb_max_size': 10000,
        'kd_batch_size': 16,
        
        # Loss settings
        'lambda_kd': 0.5,  # Weight for KD loss in L_total
        'grpo_config': {
            'beta': 0.1,  # KL divergence coefficient
            'temperature': 1.0,
        },
        'kd_config': {
            'temperature': 2.0,
            'loss_type': 'cross_entropy',  # 'kl', 'mse', or 'cross_entropy'
        },
        
        # Training settings
        'learning_rate': 1e-5,
        'weight_decay': 0.01,
        'max_grad_norm': 1.0,
        'max_epochs': 100,
        'tasks_per_epoch': 10,
        'max_steps': 25,  # Max steps per task
        
        # Checkpointing
        'save_every': 10,  # Save checkpoint every N epochs
        
        # Device
        'device': 'cuda',  # 'cuda' or 'cpu'
    }


def create_training_config(
    num_students: int = 4,
    teacher_model: str = 'gpt-4',
    api_key: str = '',
    base_url: str = '',
    lambda_kd: float = 0.5,
    learning_rate: float = 1e-5,
    **kwargs
) -> Dict[str, Any]:
    """
    Create a training configuration with custom parameters
    
    Args:
        num_students: Number of students in population
        teacher_model: Teacher model name
        api_key: API key for teacher model
        base_url: Base URL for API calls
        lambda_kd: Weight for KD loss
        learning_rate: Learning rate
        **kwargs: Additional config overrides
    
    Returns:
        Complete configuration dict
    """
    config = get_default_config()
    
    # Update with provided parameters
    config.update({
        'num_students': num_students,
        'teacher_model': teacher_model,
        'api_key': api_key,
        'base_url': base_url,
        'lambda_kd': lambda_kd,
        'learning_rate': learning_rate,
    })
    
    # Apply additional overrides
    config.update(kwargs)
    
    return config

