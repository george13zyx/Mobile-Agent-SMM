"""
Unified Gradient Training Pipeline for Mobile-Agent-v3
Combines GRPO (Group Relative Policy Optimization) and Knowledge Distillation
"""

from .student_population import StudentPopulation
from .teacher import TeacherReflector, TeacherCurator
from .knowledge_base import KnowledgeBase
from .losses import GRPOLoss, KDLoss, UnifiedLoss
from .trainer import UnifiedTrainer

__all__ = [
    'StudentPopulation',
    'TeacherReflector',
    'TeacherCurator',
    'KnowledgeBase',
    'GRPOLoss',
    'KDLoss',
    'UnifiedLoss',
    'UnifiedTrainer',
]

