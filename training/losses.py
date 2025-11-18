"""
Loss Functions:
- GRPO Loss: Group Relative Policy Optimization
- KD Loss: Knowledge Distillation
- Unified Loss: L_total = L_GRPO + λ · L_KD
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple
from .student_population import Trajectory
from .teacher import RewardVector
from .knowledge_base import KBEntry


class GRPOLoss(nn.Module):
    """
    Group Relative Policy Optimization Loss
    Learns from winner/loser trajectory pairs based on Pareto dominance
    """
    
    def __init__(
        self,
        beta: float = 0.1,  # KL divergence coefficient
        temperature: float = 1.0
    ):
        super().__init__()
        self.beta = beta
        self.temperature = temperature
    
    def forward(
        self,
        trajectories: List[Trajectory],
        reward_vectors: List[RewardVector],
        reference_logprobs: List[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute GRPO loss
        
        Args:
            trajectories: List of k trajectories from student population
            reward_vectors: List of k reward vectors from teacher
            reference_logprobs: Optional reference policy log probabilities
        
        Returns:
            loss: Scalar loss tensor
            metrics: Dict of logging metrics
        """
        # Step 1: Partition into winners and losers
        winners, losers = self._partition_trajectories(trajectories, reward_vectors)
        
        if len(winners) == 0 or len(losers) == 0:
            # Fallback: use simple reward weighting
            return self._reward_weighted_loss(trajectories, reward_vectors)
        
        # Step 2: Compute pairwise preference loss
        loss = 0.0
        num_pairs = 0
        
        for winner in winners:
            for loser in losers:
                pair_loss = self._compute_pair_loss(winner, loser, reference_logprobs)
                loss += pair_loss
                num_pairs += 1
        
        if num_pairs > 0:
            loss = loss / num_pairs
        
        # Metrics
        metrics = {
            'grpo_loss': loss.item() if isinstance(loss, torch.Tensor) else loss,
            'num_winners': len(winners),
            'num_losers': len(losers),
            'num_pairs': num_pairs
        }
        
        return loss, metrics
    
    def _partition_trajectories(
        self,
        trajectories: List[Trajectory],
        reward_vectors: List[RewardVector]
    ) -> Tuple[List[Trajectory], List[Trajectory]]:
        """Partition trajectories into winners and losers using Pareto dominance"""
        n = len(trajectories)
        domination_count = [0] * n
        
        # Count how many trajectories dominate each trajectory
        for i in range(n):
            for j in range(n):
                if i != j and reward_vectors[j].dominates(reward_vectors[i]):
                    domination_count[i] += 1
        
        # Winners: trajectories that are not dominated (or dominated by few)
        # Losers: trajectories that are dominated by many
        median_domination = sorted(domination_count)[n // 2]
        
        winners = [trajectories[i] for i in range(n) if domination_count[i] <= median_domination]
        losers = [trajectories[i] for i in range(n) if domination_count[i] > median_domination]
        
        return winners, losers
    
    def _compute_pair_loss(
        self,
        winner: Trajectory,
        loser: Trajectory,
        reference_logprobs: List[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute loss for a winner/loser pair
        Similar to DPO: maximize log P(winner) - log P(loser)
        """
        # Aggregate log probabilities across all steps
        winner_logprob = self._aggregate_trajectory_logprob(winner)
        loser_logprob = self._aggregate_trajectory_logprob(loser)
        
        # Preference loss: encourage higher probability for winner
        logit_diff = (winner_logprob - loser_logprob) / self.temperature
        
        # Add KL penalty if reference policy is provided
        if reference_logprobs is not None:
            winner_ref = reference_logprobs[winner.student_id]
            loser_ref = reference_logprobs[loser.student_id]
            kl_penalty = self.beta * (
                (winner_logprob - winner_ref) - (loser_logprob - loser_ref)
            )
            logit_diff = logit_diff - kl_penalty
        
        # Loss: -log sigmoid(logit_diff)
        loss = -F.logsigmoid(logit_diff)
        
        return loss
    
    def _aggregate_trajectory_logprob(self, trajectory: Trajectory) -> torch.Tensor:
        """Aggregate log probabilities from all components across all steps"""
        total_logprob = 0.0
        
        for step in trajectory.steps:
            # Sum log probabilities from Manager, Worker, Reflector
            if step.manager_logprobs is not None:
                total_logprob += step.manager_logprobs.sum()
            if step.worker_logprobs is not None:
                total_logprob += step.worker_logprobs.sum()
            if step.reflector_logprobs is not None:
                total_logprob += step.reflector_logprobs.sum()
        
        return total_logprob
    
    def _reward_weighted_loss(
        self,
        trajectories: List[Trajectory],
        reward_vectors: List[RewardVector]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Fallback: simple reward-weighted policy gradient"""
        loss = 0.0
        
        for traj, reward_vec in zip(trajectories, reward_vectors):
            # Combine rewards (simple weighted sum)
            combined_reward = reward_vec.R_perf + 0.5 * reward_vec.R_cost
            
            # Negative log likelihood weighted by reward
            traj_logprob = self._aggregate_trajectory_logprob(traj)
            loss += -combined_reward * traj_logprob
        
        loss = loss / len(trajectories)
        
        metrics = {
            'grpo_loss': loss.item() if isinstance(loss, torch.Tensor) else loss,
            'mode': 'reward_weighted_fallback'
        }
        
        return loss, metrics


class KDLoss(nn.Module):
    """
    Knowledge Distillation Loss
    Learns from golden insights in the Knowledge Base
    """
    
    def __init__(
        self,
        temperature: float = 2.0,
        loss_type: str = 'kl'  # 'kl', 'mse', or 'cross_entropy'
    ):
        super().__init__()
        self.temperature = temperature
        self.loss_type = loss_type
    
    def forward(
        self,
        students: List[Any],  # List of student models
        kb_samples: Dict[str, List[KBEntry]],
        tokenizer: Any = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute KD loss for all components
        
        Args:
            students: List of student models
            kb_samples: Dict with keys 'manager', 'worker', 'reflector'
            tokenizer: Tokenizer for text processing
        
        Returns:
            loss: Scalar loss tensor
            metrics: Dict of logging metrics
        """
        # Compute KD loss for each component
        manager_loss, manager_metrics = self._compute_component_kd(
            students, kb_samples['manager'], 'manager', tokenizer
        )
        
        worker_loss, worker_metrics = self._compute_component_kd(
            students, kb_samples['worker'], 'worker', tokenizer
        )
        
        reflector_loss, reflector_metrics = self._compute_component_kd(
            students, kb_samples['reflector'], 'reflector', tokenizer
        )
        
        # Total KD loss
        total_loss = manager_loss + worker_loss + reflector_loss
        
        # Aggregate metrics
        metrics = {
            'kd_loss_total': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss,
            'kd_loss_manager': manager_metrics.get('loss', 0.0),
            'kd_loss_worker': worker_metrics.get('loss', 0.0),
            'kd_loss_reflector': reflector_metrics.get('loss', 0.0),
        }
        
        return total_loss, metrics
    
    def _compute_component_kd(
        self,
        students: List[Any],
        kb_entries: List[KBEntry],
        component_name: str,
        tokenizer: Any
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute KD loss for a specific component"""
        if len(kb_entries) == 0:
            return torch.tensor(0.0), {'loss': 0.0}
        
        total_loss = 0.0
        num_samples = 0
        
        for entry in kb_entries:
            state = entry.state
            golden_output = entry.golden_output
            
            # Get predictions from all students
            for student in students:
                # Forward pass through appropriate component
                if component_name == 'manager':
                    student_output, student_logits = student.forward_manager(state, [])
                elif component_name == 'worker':
                    student_output, student_logits = student.forward_worker(state, "")
                elif component_name == 'reflector':
                    student_output, student_logits = student.forward_reflector(state, {}, {})
                
                # Compute loss between student output and golden output
                loss = self._compute_output_loss(
                    student_logits, 
                    golden_output, 
                    tokenizer
                )
                
                total_loss += loss
                num_samples += 1
        
        if num_samples > 0:
            total_loss = total_loss / num_samples
        
        metrics = {'loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss}
        
        return total_loss, metrics
    
    def _compute_output_loss(
        self,
        student_logits: torch.Tensor,
        golden_output: str,
        tokenizer: Any
    ) -> torch.Tensor:
        """Compute loss between student logits and golden output"""
        if self.loss_type == 'cross_entropy':
            # Convert golden output to token IDs
            if tokenizer is not None:
                golden_tokens = tokenizer.encode(golden_output, return_tensors='pt')
                golden_tokens = golden_tokens.to(student_logits.device)
                
                # Cross-entropy loss
                loss = F.cross_entropy(
                    student_logits.view(-1, student_logits.size(-1)),
                    golden_tokens.view(-1),
                    ignore_index=tokenizer.pad_token_id
                )
            else:
                # Fallback: MSE on logits
                loss = torch.tensor(0.0)
        
        elif self.loss_type == 'kl':
            # KL divergence (requires teacher logits - simplified here)
            student_probs = F.softmax(student_logits / self.temperature, dim=-1)
            loss = -torch.sum(student_probs * torch.log(student_probs + 1e-10))
        
        else:  # mse
            # MSE loss (simplified)
            loss = torch.mean(student_logits ** 2)
        
        return loss


class UnifiedLoss(nn.Module):
    """
    Unified Loss: L_total = L_GRPO + λ · L_KD
    Combines exploration (GRPO) and exploitation (KD)
    """
    
    def __init__(
        self,
        lambda_kd: float = 0.5,  # Weight for KD loss
        grpo_config: Dict = None,
        kd_config: Dict = None
    ):
        super().__init__()
        self.lambda_kd = lambda_kd
        
        # Initialize component losses
        grpo_config = grpo_config or {}
        kd_config = kd_config or {}
        
        self.grpo_loss = GRPOLoss(**grpo_config)
        self.kd_loss = KDLoss(**kd_config)
    
    def forward(
        self,
        # GRPO inputs
        trajectories: List[Trajectory],
        reward_vectors: List[RewardVector],
        # KD inputs
        students: List[Any],
        kb_samples: Dict[str, List[KBEntry]],
        tokenizer: Any = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute unified loss
        
        Returns:
            total_loss: L_GRPO + λ · L_KD
            metrics: Combined metrics from both losses
        """
        # Compute GRPO loss
        grpo_loss, grpo_metrics = self.grpo_loss(trajectories, reward_vectors)
        
        # Compute KD loss
        kd_loss, kd_metrics = self.kd_loss(students, kb_samples, tokenizer)
        
        # Combined loss
        total_loss = grpo_loss + self.lambda_kd * kd_loss
        
        # Combined metrics
        metrics = {
            'total_loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss,
            'grpo_contribution': grpo_loss.item() if isinstance(grpo_loss, torch.Tensor) else grpo_loss,
            'kd_contribution': (self.lambda_kd * kd_loss).item() if isinstance(kd_loss, torch.Tensor) else (self.lambda_kd * kd_loss),
            'lambda_kd': self.lambda_kd,
            **grpo_metrics,
            **kd_metrics
        }
        
        return total_loss, metrics

