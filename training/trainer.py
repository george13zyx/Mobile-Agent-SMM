"""
Unified Trainer for Mobile-Agent-v3 Population
Main training loop combining GRPO and KD
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from typing import List, Dict, Any, Optional
import os
import time
import json
from tqdm import tqdm

from .student_population import StudentPopulation, Trajectory
from .teacher import TeacherReflector, TeacherCurator, RewardVector
from .knowledge_base import KnowledgeBase
from .losses import UnifiedLoss


class UnifiedTrainer:
    """
    Main training loop implementing the unified gradient closed-loop pipeline:
    
    [k Students] → Parallel Explore → [Teacher] Evaluate & Curate → 
    [KB] Store Insights → [Compute L_total] → [Backprop] Update All Students
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        save_dir: str = "./checkpoints",
        log_dir: str = "./logs"
    ):
        self.config = config
        self.save_dir = save_dir
        self.log_dir = log_dir
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create directories
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Initialize components
        self._initialize_components()
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir)
        
        # Training statistics
        self.global_step = 0
        self.epoch = 0
        
    def _initialize_components(self):
        """Initialize all training components"""
        config = self.config
        
        # 1. Student Population (k agents)
        print("Initializing student population...")
        self.population = StudentPopulation(
            k=config['num_students'],
            base_model_config=config['model_config'],
            device=self.device
        )
        
        # 2. Teacher Models
        print("Initializing teacher models...")
        self.teacher_reflector = TeacherReflector(
            model_name=config.get('teacher_model', 'gpt-4'),
            api_key=config.get('api_key'),
            base_url=config.get('base_url')
        )
        
        self.teacher_curator = TeacherCurator(
            model_name=config.get('teacher_model', 'gpt-4'),
            api_key=config.get('api_key'),
            base_url=config.get('base_url'),
            confidence_threshold=config.get('curator_confidence', 0.7)
        )
        
        # 3. Knowledge Base
        print("Initializing knowledge base...")
        self.knowledge_base = KnowledgeBase(
            max_size_per_component=config.get('kb_max_size', 10000),
            save_dir=os.path.join(self.save_dir, 'knowledge_base')
        )
        
        # 4. Unified Loss
        print("Initializing loss function...")
        self.loss_fn = UnifiedLoss(
            lambda_kd=config.get('lambda_kd', 0.5),
            grpo_config=config.get('grpo_config', {}),
            kd_config=config.get('kd_config', {})
        )
        
        # 5. Optimizer
        print("Initializing optimizer...")
        all_params = self.population.get_all_parameters()
        self.optimizer = optim.AdamW(
            all_params,
            lr=config.get('learning_rate', 1e-5),
            weight_decay=config.get('weight_decay', 0.01)
        )
        
        # 6. Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('max_epochs', 100)
        )
        
        print("✓ All components initialized")
    
    def train(
        self,
        task_pool: List[str],
        env_pool: List[Any],
        num_epochs: int = 100,
        tasks_per_epoch: int = 10
    ):
        """
        Main training loop
        
        Args:
            task_pool: Pool of tasks for training
            env_pool: Pool of environments (one per student)
            num_epochs: Number of training epochs
            tasks_per_epoch: Number of task batches per epoch
        """
        print(f"\n{'='*60}")
        print(f"Starting Unified Gradient Training")
        print(f"{'='*60}")
        print(f"Configuration:")
        print(f"  - Num students (k): {self.config['num_students']}")
        print(f"  - Num epochs: {num_epochs}")
        print(f"  - Tasks per epoch: {tasks_per_epoch}")
        print(f"  - Lambda KD: {self.config.get('lambda_kd', 0.5)}")
        print(f"  - Device: {self.device}")
        print(f"{'='*60}\n")
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_start_time = time.time()
            
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")
            
            epoch_metrics = self._train_epoch(
                task_pool, 
                env_pool, 
                tasks_per_epoch
            )
            
            # Log epoch metrics
            self._log_epoch_metrics(epoch, epoch_metrics)
            
            # Save checkpoints
            if (epoch + 1) % self.config.get('save_every', 10) == 0:
                self._save_checkpoint(epoch)
            
            epoch_time = time.time() - epoch_start_time
            print(f"\nEpoch {epoch + 1} completed in {epoch_time:.2f}s")
            print(f"Average loss: {epoch_metrics.get('avg_total_loss', 0.0):.4f}")
            
            # Update learning rate
            self.scheduler.step()
        
        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"{'='*60}")
        
        # Final save
        self._save_checkpoint(num_epochs - 1, final=True)
        self.writer.close()
    
    def _train_epoch(
        self,
        task_pool: List[str],
        env_pool: List[Any],
        tasks_per_epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch"""
        epoch_metrics = {
            'total_loss': [],
            'grpo_loss': [],
            'kd_loss': [],
            'num_trajectories': 0,
            'num_insights': 0
        }
        
        for iteration in tqdm(range(tasks_per_epoch), desc=f"Epoch {self.epoch + 1}"):
            iteration_start_time = time.time()
            
            # Sample tasks for this iteration
            import random
            tasks = random.sample(task_pool, min(self.config['num_students'], len(task_pool)))
            
            # Single training iteration
            metrics = self._training_iteration(tasks, env_pool)
            
            # Accumulate metrics
            for key in ['total_loss', 'grpo_loss', 'kd_loss']:
                if key in metrics:
                    epoch_metrics[key].append(metrics[key])
            
            epoch_metrics['num_trajectories'] += metrics.get('num_trajectories', 0)
            epoch_metrics['num_insights'] += metrics.get('num_insights', 0)
            
            # Log to TensorBoard
            self._log_iteration_metrics(metrics)
            
            self.global_step += 1
            
            if (iteration + 1) % 10 == 0:
                print(f"  Iteration {iteration + 1}/{tasks_per_epoch} | "
                      f"Loss: {metrics.get('total_loss', 0.0):.4f} | "
                      f"Time: {time.time() - iteration_start_time:.2f}s")
        
        # Compute epoch averages
        epoch_avg = {
            'avg_total_loss': sum(epoch_metrics['total_loss']) / len(epoch_metrics['total_loss']) if epoch_metrics['total_loss'] else 0.0,
            'avg_grpo_loss': sum(epoch_metrics['grpo_loss']) / len(epoch_metrics['grpo_loss']) if epoch_metrics['grpo_loss'] else 0.0,
            'avg_kd_loss': sum(epoch_metrics['kd_loss']) / len(epoch_metrics['kd_loss']) if epoch_metrics['kd_loss'] else 0.0,
            'num_trajectories': epoch_metrics['num_trajectories'],
            'num_insights': epoch_metrics['num_insights']
        }
        
        return epoch_avg
    
    def _training_iteration(
        self,
        tasks: List[str],
        env_pool: List[Any]
    ) -> Dict[str, float]:
        """
        Single training iteration implementing the unified closed-loop:
        
        Phase 1: Parallel Exploration
        Phase 2: Teacher Evaluation & Curation
        Phase 3: Unified Loss Computation
        Phase 4: Backpropagation & Update
        """
        # ======================
        # Phase 1: Exploration (Parallel or Sequential)
        # ======================
        execution_mode = self.config.get('execution_mode', 'parallel')
        
        if execution_mode == 'sequential':
            # Sequential execution: one student at a time (memory-efficient)
            seq_config = self.config.get('sequential_config', {})
            trajectories = self.population.sequential_explore(
                tasks=tasks,
                env_pool=env_pool,
                max_steps=self.config.get('max_steps', 25),
                clear_cache=seq_config.get('clear_cache_after_each', True),
                unload_model=seq_config.get('unload_model_after_each', True),
                show_progress=seq_config.get('show_progress', True)
            )
        else:
            # Parallel execution: all students at once (faster but more memory)
            trajectories = self.population.parallel_explore(
                tasks=tasks,
                env_pool=env_pool,
                max_steps=self.config.get('max_steps', 25)
            )
        
        # ======================
        # Phase 2: Teacher Evaluation & Curation
        # ======================
        
        # 2.1: Teacher Reflection (generate reward vectors for GRPO)
        reward_vectors = self.teacher_reflector.evaluate_trajectories(trajectories)
        
        # 2.2: Teacher Curation (generate insights for KD)
        insights = self.teacher_curator.curate_insights(
            trajectories,
            reward_vectors,
            top_k=self.config.get('curator_top_k', 3)
        )
        
        # Add insights to knowledge base
        self.knowledge_base.add_insights(insights)
        
        # ======================
        # Phase 3: Unified Loss Computation
        # ======================
        
        # Sample from knowledge base for distillation
        kb_samples = self.knowledge_base.sample_for_distillation(
            batch_size_per_component=self.config.get('kd_batch_size', 16)
        )
        
        # Compute unified loss
        total_loss, loss_metrics = self.loss_fn(
            trajectories=trajectories,
            reward_vectors=reward_vectors,
            students=self.population.students,
            kb_samples=kb_samples,
            tokenizer=None  # Add tokenizer if needed
        )
        
        # ======================
        # Phase 4: Backpropagation & Update
        # ======================
        
        self.optimizer.zero_grad()
        
        if isinstance(total_loss, torch.Tensor):
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.population.get_all_parameters(),
                self.config.get('max_grad_norm', 1.0)
            )
            
            self.optimizer.step()
        
        # Prepare metrics
        metrics = {
            'total_loss': loss_metrics.get('total_loss', 0.0),
            'grpo_loss': loss_metrics.get('grpo_contribution', 0.0),
            'kd_loss': loss_metrics.get('kd_contribution', 0.0),
            'num_trajectories': len(trajectories),
            'num_insights': len(insights),
            'kb_size': self.knowledge_base.get_statistics()['total_size'],
            **loss_metrics
        }
        
        return metrics
    
    def _log_iteration_metrics(self, metrics: Dict[str, float]):
        """Log metrics to TensorBoard"""
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'train/{key}', value, self.global_step)
    
    def _log_epoch_metrics(self, epoch: int, metrics: Dict[str, float]):
        """Log epoch-level metrics"""
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'epoch/{key}', value, epoch)
        
        # Log KB statistics
        kb_stats = self.knowledge_base.get_statistics()
        for key, value in kb_stats.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'kb/{key}', value, epoch)
        
        # Log learning rate
        current_lr = self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar('train/learning_rate', current_lr, epoch)
    
    def _save_checkpoint(self, epoch: int, final: bool = False):
        """Save training checkpoint"""
        checkpoint_name = 'final' if final else f'epoch_{epoch}'
        checkpoint_path = os.path.join(self.save_dir, f'checkpoint_{checkpoint_name}.pt')
        
        print(f"Saving checkpoint to {checkpoint_path}")
        
        # Save student population
        self.population.save_population(self.save_dir, epoch)
        
        # Save knowledge base
        self.knowledge_base.save_all(epoch)
        
        # Save trainer state
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config
        }, checkpoint_path)
        
        # Save config
        config_path = os.path.join(self.save_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        
        print(f"✓ Checkpoint saved")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint"""
        print(f"Loading checkpoint from {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path)
        
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load student population
        self.population.load_population(self.save_dir, self.epoch)
        
        # Load knowledge base
        self.knowledge_base.load_all(self.epoch)
        
        print(f"✓ Checkpoint loaded (epoch {self.epoch}, step {self.global_step})")

