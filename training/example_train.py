"""
Example training script demonstrating the unified gradient training pipeline

Note: The training module is now located at the project root (training/),
      not inside android_world_v3/. This makes it a reusable, independent module.
"""

import sys
import os

# Add project root to path if needed
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.trainer import UnifiedTrainer
from training.config import create_training_config


def create_mock_environment():
    """Create a mock environment for testing"""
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
    """Main training script"""
    
    # ========================================
    # Configuration
    # ========================================
    
    config = create_training_config(
        num_students=4,  # Train 4 students in parallel
        teacher_model='gpt-4',
        api_key='your-api-key-here',  # Replace with your API key
        base_url='https://api.openai.com/v1',  # Or your custom base URL
        lambda_kd=0.5,  # Balance between GRPO and KD
        learning_rate=1e-5,
        max_epochs=50,
        tasks_per_epoch=10,
        save_every=5
    )
    
    print("Training Configuration:")
    print(f"  Number of students: {config['num_students']}")
    print(f"  Teacher model: {config['teacher_model']}")
    print(f"  Lambda KD: {config['lambda_kd']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Max epochs: {config['max_epochs']}")
    print()
    
    # ========================================
    # Initialize Trainer
    # ========================================
    
    trainer = UnifiedTrainer(
        config=config,
        save_dir='./checkpoints',
        log_dir='./logs'
    )
    
    # ========================================
    # Prepare Task Pool and Environments
    # ========================================
    
    # Example task pool for mobile agents
    task_pool = [
        "Open YouTube and search for 'mobile agents'",
        "Create a new note in Notes app with title 'Meeting'",
        "Check the weather in New York",
        "Set an alarm for 8:00 AM",
        "Search for 'restaurants nearby' in Maps",
        "Send a message 'Hello' to contact John",
        "Take a screenshot and save it",
        "Open Settings and toggle WiFi",
        "Search for 'BABA stock price' in browser",
        "Create a calendar event for tomorrow at 2 PM"
    ]
    
    # Create environment pool (one per student)
    env_pool = [create_mock_environment() for _ in range(config['num_students'])]
    
    # ========================================
    # Start Training
    # ========================================
    
    try:
        trainer.train(
            task_pool=task_pool,
            env_pool=env_pool,
            num_epochs=config['max_epochs'],
            tasks_per_epoch=config['tasks_per_epoch']
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        trainer._save_checkpoint(trainer.epoch, final=True)
    except Exception as e:
        print(f"\nTraining error: {e}")
        import traceback
        traceback.print_exc()
        trainer._save_checkpoint(trainer.epoch, final=False)
    
    print("\nTraining completed!")
    print(f"Checkpoints saved to: {trainer.save_dir}")
    print(f"Logs saved to: {trainer.log_dir}")


if __name__ == "__main__":
    main()

