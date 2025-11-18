"""
Student Population Management
Manages k instances of Mobile-Agent-v3
"""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from copy import deepcopy


@dataclass
class TrajectoryStep:
    """Single step in a trajectory"""
    state: Dict[str, Any]
    manager_output: str
    manager_logprobs: torch.Tensor
    worker_output: Dict[str, Any]
    worker_logprobs: torch.Tensor
    reflector_output: str
    reflector_logprobs: torch.Tensor
    action: Dict[str, Any]
    next_state: Dict[str, Any]
    immediate_reward: float = 0.0  # 立即奖励,用于 invalid 动作等


@dataclass
class Trajectory:
    """Complete trajectory from one student"""
    student_id: int
    task: str
    steps: List[TrajectoryStep]
    total_reward: float = 0.0
    reward_vector: List[float] = None  # [R_perf, R_cost]
    success: bool = False
    
    def __post_init__(self):
        if self.reward_vector is None:
            self.reward_vector = [0.0, 0.0]


class MobileAgentStudent(nn.Module):
    """
    Single Mobile-Agent-v3 student instance
    Contains 4 trainable components: Manager, Worker, Reflector, Notetaker
    """
    
    def __init__(
        self,
        student_id: int,
        base_model: nn.Module,
        manager_head: nn.Module,
        worker_head: nn.Module,
        reflector_head: nn.Module,
        notetaker_head: nn.Module
    ):
        super().__init__()
        self.student_id = student_id
        
        # Shared backbone
        self.base_model = base_model
        
        # Specialized heads for each component
        self.manager = manager_head
        self.worker = worker_head
        self.reflector = reflector_head
        self.notetaker = notetaker_head
        
        # Buffers for tracking
        self.current_trajectory = None
        
    def forward_manager(self, state: Dict, history: List) -> Tuple[str, torch.Tensor]:
        """Manager planning phase"""
        # Extract features
        features = self.base_model(state, history)
        # Generate plan with log probabilities
        plan, logprobs = self.manager(features)
        return plan, logprobs
    
    def forward_worker(self, state: Dict, plan: str) -> Tuple[Dict, torch.Tensor]:
        """Worker execution phase"""
        features = self.base_model(state, plan)
        action, logprobs = self.worker(features)
        return action, logprobs
    
    def forward_reflector(
        self, 
        prev_state: Dict, 
        action: Dict, 
        curr_state: Dict
    ) -> Tuple[str, torch.Tensor]:
        """Reflector evaluation phase"""
        features = self.base_model(prev_state, action, curr_state)
        reflection, logprobs = self.reflector(features)
        return reflection, logprobs
    
    def forward_notetaker(self, trajectory_segment: List) -> str:
        """Notetaker knowledge extraction phase"""
        features = self.base_model(trajectory_segment)
        notes = self.notetaker(features)
        return notes
    
    def reset_trajectory(self, task: str):
        """Start a new trajectory"""
        self.current_trajectory = Trajectory(
            student_id=self.student_id,
            task=task,
            steps=[]
        )
    
    def add_step(self, step: TrajectoryStep):
        """Add a step to current trajectory"""
        if self.current_trajectory is not None:
            self.current_trajectory.steps.append(step)
    
    def get_trajectory(self) -> Trajectory:
        """Get the completed trajectory"""
        return self.current_trajectory


# Type alias for convenience
StudentAgent = MobileAgentStudent


class StudentPopulation:
    """
    Manages a population of k Mobile-Agent-v3 students
    All students share the same architecture but have independent parameters
    """
    
    def __init__(
        self,
        k: int,
        base_model_config: Dict,
        device: str = 'cuda'
    ):
        self.k = k
        self.device = device
        self.students: List[MobileAgentStudent] = []
        
        # Initialize k students
        for i in range(k):
            student = self._create_student(i, base_model_config)
            self.students.append(student.to(device))
    
    def _create_student(
        self, 
        student_id: int, 
        config: Dict
    ) -> MobileAgentStudent:
        """Create a single student instance"""
        # This is a placeholder - actual implementation depends on your model
        # You would initialize the actual Mobile-Agent-v3 components here
        
        from transformers import AutoModel, AutoTokenizer
        
        # Base model (e.g., a large language model)
        base_model = AutoModel.from_pretrained(config['model_name'])
        
        # Specialized heads for each component
        hidden_size = base_model.config.hidden_size
        
        manager_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, config['vocab_size'])
        )
        
        worker_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, config['action_dim'])
        )
        
        reflector_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, config['vocab_size'])
        )
        
        notetaker_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, config['vocab_size'])
        )
        
        return MobileAgentStudent(
            student_id=student_id,
            base_model=base_model,
            manager_head=manager_head,
            worker_head=worker_head,
            reflector_head=reflector_head,
            notetaker_head=notetaker_head
        )
    
    def sequential_explore(
        self,
        tasks: List[str],
        env_pool: List[Any],
        max_steps: int = 25,
        clear_cache: bool = True,
        unload_model: bool = True,
        show_progress: bool = True
    ) -> List[Trajectory]:
        """
        Sequential exploration: Execute students one by one to save memory
        
        Args:
            tasks: List of tasks (one per student or shared)
            env_pool: Environment pool (can be reused)
            max_steps: Maximum steps per task
            clear_cache: Clear CUDA cache after each student
            unload_model: Unload model after each student
            show_progress: Show progress bar
            
        Returns:
            List of trajectories from all students
        """
        import torch
        import gc
        
        trajectories = []
        
        iterator = range(self.k)
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Sequential Exploration")
        
        for student_id in iterator:
            student = self.students[student_id]
            
            # Get task for this student
            task = tasks[student_id] if student_id < len(tasks) else tasks[0]
            
            # Get or reuse environment
            env = env_pool[student_id] if student_id < len(env_pool) else env_pool[0]
            
            # Execute single student
            trajectory = self._execute_single_student(
                student=student,
                student_id=student_id,
                task=task,
                env=env,
                max_steps=max_steps
            )
            
            trajectories.append(trajectory)
            
            # Memory cleanup
            if clear_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            if unload_model:
                # Optionally unload model to free memory
                # This depends on your implementation
                if hasattr(student, 'unload_model'):
                    student.unload_model()
                gc.collect()
        
        return trajectories
    
    def _execute_single_student(
        self,
        student: StudentAgent,
        student_id: int,
        task: str,
        env: Any,
        max_steps: int
    ) -> Trajectory:
        """
        Execute a single student on a task
        
        Args:
            student: Student agent instance
            student_id: Student identifier
            task: Task description
            env: Environment instance
            max_steps: Maximum steps
            
        Returns:
            Trajectory from this student
        """
        import torch
        
        # Reset environment
        state = env.reset()
        
        # Initialize trajectory
        states = [state]
        actions = []
        observations = []
        log_probs = []
        
        done = False
        step_count = 0
        
        while not done and step_count < max_steps:
            # Student takes action
            action_result = student.step(task, state)
            
            # Extract action and log_prob
            if isinstance(action_result, dict):
                action = action_result.get('action')
                log_prob = action_result.get('log_prob')
            else:
                action = action_result
                log_prob = None
            
            # Execute in environment
            next_state, reward, done, info = env.step(action)
            
            # Record
            actions.append(action)
            observations.append(info.get('observation', ''))
            states.append(next_state)
            
            if log_prob is not None:
                log_probs.append(log_prob)
            
            state = next_state
            step_count += 1
        
        # Determine final status
        final_status = 'success' if info.get('success', False) else 'failure'
        
        # Create trajectory
        trajectory = Trajectory(
            student_id=student_id,
            task=task,
            states=states,
            actions=actions,
            observations=observations,
            final_status=final_status
        )
        
        # Add log probs if available
        if log_probs:
            trajectory.log_probs = torch.stack(log_probs)
        
        return trajectory
    
    def parallel_explore(
        self,
        tasks: List[str],
        env_pool: List[Any],
        max_steps: int = 25
    ) -> List[Trajectory]:
        """
        Phase 1: Parallel Exploration
        All k students execute the same tasks in parallel
        """
        trajectories = []
        
        # Assign tasks to students
        for student, task, env in zip(self.students, tasks[:self.k], env_pool[:self.k]):
            student.reset_trajectory(task)
            trajectory = self._execute_task(student, task, env, max_steps)
            trajectories.append(trajectory)
        
        return trajectories
    
    def _execute_task(
        self,
        student: MobileAgentStudent,
        task: str,
        env: Any,
        max_steps: int
    ) -> Trajectory:
        """Execute a single task with one student"""
        student.eval()  # Evaluation mode for inference
        
        state = env.reset()
        history = []
        
        for step_idx in range(max_steps):
            # Manager planning
            with torch.no_grad():
                plan, manager_logprobs = student.forward_manager(state, history)
            
            # Worker execution
            with torch.no_grad():
                action, worker_logprobs = student.forward_worker(state, plan)
            
            # Environment step
            next_state, reward, done, info = env.step(action)
            
            # Reflector evaluation
            with torch.no_grad():
                reflection, reflector_logprobs = student.forward_reflector(
                    state, action, next_state
                )
            
            # Record step
            step = TrajectoryStep(
                state=deepcopy(state),
                manager_output=plan,
                manager_logprobs=manager_logprobs,
                worker_output=action,
                worker_logprobs=worker_logprobs,
                reflector_output=reflection,
                reflector_logprobs=reflector_logprobs,
                action=action,
                next_state=deepcopy(next_state)
            )
            
            student.add_step(step)
            history.append({'plan': plan, 'action': action, 'reflection': reflection})
            
            state = next_state
            
            if done:
                break
        
        trajectory = student.get_trajectory()
        trajectory.success = info.get('success', False)
        
        return trajectory
    
    def get_all_parameters(self) -> List[nn.Parameter]:
        """Get all trainable parameters from all students"""
        params = []
        for student in self.students:
            params.extend(list(student.parameters()))
        return params
    
    def save_population(self, save_dir: str, epoch: int):
        """Save all student weights"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for i, student in enumerate(self.students):
            save_path = os.path.join(save_dir, f"student_{i}_epoch_{epoch}.pt")
            torch.save(student.state_dict(), save_path)
    
    def load_population(self, load_dir: str, epoch: int):
        """Load all student weights"""
        import os
        
        for i, student in enumerate(self.students):
            load_path = os.path.join(load_dir, f"student_{i}_epoch_{epoch}.pt")
            student.load_state_dict(torch.load(load_path))

