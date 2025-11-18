"""
Teacher Models: T_Reflector and T_Curator
Provides evaluation and knowledge extraction for student trajectories
"""

import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .student_population import Trajectory, TrajectoryStep


@dataclass
class RewardVector:
    """Multi-objective reward vector"""
    R_perf: float  # Performance reward (task success)
    R_cost: float  # Cost reward (efficiency)
    
    def to_list(self) -> List[float]:
        return [self.R_perf, self.R_cost]
    
    def dominates(self, other: 'RewardVector') -> bool:
        """Check if this reward Pareto-dominates another"""
        return (self.R_perf >= other.R_perf and self.R_cost >= other.R_cost) and \
               (self.R_perf > other.R_perf or self.R_cost > other.R_cost)


@dataclass
class Insight:
    """A golden insight extracted by T_Curator"""
    component: str  # 'manager', 'worker', or 'reflector'
    state: Dict[str, Any]
    golden_output: str  # The ideal output for this state
    confidence: float  # Curator's confidence in this insight
    source_trajectory_id: int
    

class TeacherReflector:
    """
    T_Reflector: Evaluates complete trajectories and assigns reward vectors
    This can be a large external model (e.g., GPT-4, Claude-3)
    """
    
    def __init__(
        self,
        model_name: str = "gpt-4",
        api_key: str = None,
        base_url: str = None
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        
        # Initialize the teacher LLM
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def evaluate_trajectories(
        self, 
        trajectories: List[Trajectory]
    ) -> List[RewardVector]:
        """
        Phase 2.1: Teacher Reflection
        Evaluate all k trajectories and assign reward vectors
        """
        reward_vectors = []
        
        for traj in trajectories:
            reward_vec = self._evaluate_single_trajectory(traj)
            reward_vectors.append(reward_vec)
            traj.reward_vector = reward_vec.to_list()
        
        return reward_vectors
    
    def _evaluate_single_trajectory(self, trajectory: Trajectory) -> RewardVector:
        """Evaluate a single trajectory"""
        # Build evaluation prompt
        prompt = self._build_evaluation_prompt(trajectory)
        
        try:
            # Call teacher LLM
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator for mobile agent trajectories."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0
            )
            
            # Parse response
            eval_text = response.choices[0].message.content
            reward_vec = self._parse_evaluation(eval_text, trajectory)
            
        except Exception as e:
            print(f"Warning: Teacher evaluation failed for trajectory {trajectory.student_id}: {e}")
            # Fallback to heuristic evaluation
            reward_vec = self._heuristic_evaluation(trajectory)
        
        return reward_vec
    
    def _build_evaluation_prompt(self, trajectory: Trajectory) -> str:
        """Build a detailed evaluation prompt"""
        prompt = f"""
Evaluate the following mobile agent trajectory for the task: "{trajectory.task}"

Trajectory Summary:
- Student ID: {trajectory.student_id}
- Number of steps: {len(trajectory.steps)}
- Task success: {trajectory.success}

Steps:
"""
        for i, step in enumerate(trajectory.steps, 1):
            prompt += f"\nStep {i}:\n"
            prompt += f"  Manager Plan: {step.manager_output}\n"
            prompt += f"  Worker Action: {step.worker_output}\n"
            prompt += f"  Reflector: {step.reflector_output}\n"
        
        prompt += """

Please evaluate this trajectory on two dimensions:
1. R_perf (Performance): Did the agent successfully complete the task? (Range: -1.0 to 1.0)
   - 1.0: Perfect completion
   - 0.0: Partial completion
   - -1.0: Complete failure

2. R_cost (Efficiency): How efficient was the agent? (Range: 0.0 to 1.0)
   - 1.0: Highly efficient (minimal steps, no errors)
   - 0.5: Moderate efficiency
   - 0.0: Very inefficient (many wasted steps, errors)

Respond in the format:
R_perf: <score>
R_cost: <score>
Reasoning: <brief explanation>
"""
        return prompt
    
    def _parse_evaluation(self, eval_text: str, trajectory: Trajectory) -> RewardVector:
        """Parse evaluation text into reward vector"""
        import re
        
        # Extract R_perf
        r_perf_match = re.search(r'R_perf:\s*([-\d.]+)', eval_text)
        r_perf = float(r_perf_match.group(1)) if r_perf_match else 0.0
        
        # Extract R_cost
        r_cost_match = re.search(r'R_cost:\s*([\d.]+)', eval_text)
        r_cost = float(r_cost_match.group(1)) if r_cost_match else 0.5
        
        return RewardVector(R_perf=r_perf, R_cost=r_cost)
    
    def _heuristic_evaluation(self, trajectory: Trajectory) -> RewardVector:
        """Fallback heuristic evaluation"""
        # Simple heuristic based on success and efficiency
        r_perf = 1.0 if trajectory.success else -0.5
        r_cost = max(0.0, 1.0 - (len(trajectory.steps) / 25.0))  # Penalize longer trajectories
        
        return RewardVector(R_perf=r_perf, R_cost=r_cost)


class TeacherCurator:
    """
    T_Curator: Analyzes trajectories and extracts golden insights
    Populates the Knowledge Base with high-quality examples
    """
    
    def __init__(
        self,
        model_name: str = "gpt-4",
        api_key: str = None,
        base_url: str = None,
        confidence_threshold: float = 0.7
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.confidence_threshold = confidence_threshold
        
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def curate_insights(
        self,
        trajectories: List[Trajectory],
        reward_vectors: List[RewardVector],
        top_k: int = 3
    ) -> List[Insight]:
        """
        Phase 2.2: Teacher Curation
        Analyze trajectories and extract golden insights
        """
        # Sort trajectories by Pareto ranking
        ranked_indices = self._pareto_rank(reward_vectors)
        top_trajectories = [trajectories[i] for i in ranked_indices[:top_k]]
        
        all_insights = []
        
        for traj in top_trajectories:
            insights = self._extract_insights_from_trajectory(traj)
            all_insights.extend(insights)
        
        # Filter by confidence
        high_confidence_insights = [
            ins for ins in all_insights 
            if ins.confidence >= self.confidence_threshold
        ]
        
        return high_confidence_insights
    
    def _pareto_rank(self, reward_vectors: List[RewardVector]) -> List[int]:
        """Rank trajectories by Pareto dominance"""
        n = len(reward_vectors)
        domination_count = [0] * n  # How many solutions dominate this one
        
        for i in range(n):
            for j in range(n):
                if i != j and reward_vectors[j].dominates(reward_vectors[i]):
                    domination_count[i] += 1
        
        # Sort by domination count (lower is better)
        ranked_indices = sorted(range(n), key=lambda i: domination_count[i])
        return ranked_indices
    
    def _extract_insights_from_trajectory(
        self, 
        trajectory: Trajectory
    ) -> List[Insight]:
        """Extract insights from a high-quality trajectory"""
        insights = []
        
        for step in trajectory.steps:
            # Extract Manager insight
            manager_insight = self._generate_golden_manager(step, trajectory)
            if manager_insight:
                insights.append(manager_insight)
            
            # Extract Worker insight
            worker_insight = self._generate_golden_worker(step, trajectory)
            if worker_insight:
                insights.append(worker_insight)
            
            # Extract Reflector insight
            reflector_insight = self._generate_golden_reflector(step, trajectory)
            if reflector_insight:
                insights.append(reflector_insight)
        
        return insights
    
    def _generate_golden_manager(
        self, 
        step: TrajectoryStep, 
        trajectory: Trajectory
    ) -> Insight:
        """Generate golden Manager output"""
        prompt = f"""
Task: {trajectory.task}
Current State: {step.state}
Student Manager Output: {step.manager_output}

As an expert planner, provide the IDEAL plan for this state.
The plan should be concise, actionable, and lead to task completion.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert mobile agent planner."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            
            golden_output = response.choices[0].message.content
            
            return Insight(
                component='manager',
                state=step.state,
                golden_output=golden_output,
                confidence=0.9,  # Could be improved with self-consistency
                source_trajectory_id=trajectory.student_id
            )
        except Exception as e:
            print(f"Warning: Golden Manager generation failed: {e}")
            return None
    
    def _generate_golden_worker(
        self, 
        step: TrajectoryStep, 
        trajectory: Trajectory
    ) -> Insight:
        """Generate golden Worker output"""
        prompt = f"""
Task: {trajectory.task}
Current State: {step.state}
Manager Plan: {step.manager_output}
Student Worker Action: {step.worker_output}

As an expert mobile UI operator, provide the IDEAL action for this state and plan.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert mobile UI operator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            
            golden_output = response.choices[0].message.content
            
            return Insight(
                component='worker',
                state=step.state,
                golden_output=golden_output,
                confidence=0.85,
                source_trajectory_id=trajectory.student_id
            )
        except Exception as e:
            print(f"Warning: Golden Worker generation failed: {e}")
            return None
    
    def _generate_golden_reflector(
        self, 
        step: TrajectoryStep, 
        trajectory: Trajectory
    ) -> Insight:
        """Generate golden Reflector output"""
        prompt = f"""
Previous State: {step.state}
Action Taken: {step.action}
Next State: {step.next_state}
Student Reflector Output: {step.reflector_output}

As an expert evaluator, provide the IDEAL reflection for this state transition.
Identify whether the action was successful and why.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert action evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            
            golden_output = response.choices[0].message.content
            
            return Insight(
                component='reflector',
                state={'prev': step.state, 'action': step.action, 'next': step.next_state},
                golden_output=golden_output,
                confidence=0.8,
                source_trajectory_id=trajectory.student_id
            )
        except Exception as e:
            print(f"Warning: Golden Reflector generation failed: {e}")
            return None

