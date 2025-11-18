"""
Knowledge Base (KB)
Stores categorized (state, insight) pairs for knowledge distillation
"""

import torch
import pickle
import json
from typing import List, Dict, Any, Tuple
from collections import defaultdict
from dataclasses import dataclass, asdict
from .teacher import Insight


@dataclass
class KBEntry:
    """Single entry in Knowledge Base"""
    state: Dict[str, Any]
    golden_output: str
    confidence: float
    source_id: int
    timestamp: float
    

class ComponentKB:
    """Knowledge Base for a single component (Manager/Worker/Reflector)"""
    
    def __init__(self, component_name: str, max_size: int = 10000):
        self.component_name = component_name
        self.max_size = max_size
        self.entries: List[KBEntry] = []
        self.index = 0  # For round-robin replacement
    
    def add(self, insight: Insight):
        """Add an insight to the KB"""
        import time
        
        entry = KBEntry(
            state=insight.state,
            golden_output=insight.golden_output,
            confidence=insight.confidence,
            source_id=insight.source_trajectory_id,
            timestamp=time.time()
        )
        
        if len(self.entries) < self.max_size:
            self.entries.append(entry)
        else:
            # Replace oldest entry (FIFO)
            self.entries[self.index] = entry
            self.index = (self.index + 1) % self.max_size
    
    def sample(self, batch_size: int) -> List[KBEntry]:
        """Sample a batch of entries"""
        import random
        
        if len(self.entries) == 0:
            return []
        
        # Sample with probability proportional to confidence
        weights = [entry.confidence for entry in self.entries]
        total_weight = sum(weights)
        
        if total_weight == 0:
            # Uniform sampling if all confidences are 0
            return random.sample(self.entries, min(batch_size, len(self.entries)))
        
        # Weighted sampling
        probabilities = [w / total_weight for w in weights]
        sampled_indices = torch.multinomial(
            torch.tensor(probabilities),
            num_samples=min(batch_size, len(self.entries)),
            replacement=False
        )
        
        return [self.entries[i] for i in sampled_indices]
    
    def get_high_confidence_entries(self, threshold: float = 0.8) -> List[KBEntry]:
        """Get entries above confidence threshold"""
        return [entry for entry in self.entries if entry.confidence >= threshold]
    
    def size(self) -> int:
        """Get current size"""
        return len(self.entries)
    
    def save(self, filepath: str):
        """Save KB to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.entries, f)
    
    def load(self, filepath: str):
        """Load KB from disk"""
        with open(filepath, 'rb') as f:
            self.entries = pickle.load(f)


class KnowledgeBase:
    """
    Unified Knowledge Base with separate stores for each component
    KB_Manager, KB_Worker, KB_Reflector
    """
    
    def __init__(
        self,
        max_size_per_component: int = 10000,
        save_dir: str = "./knowledge_base"
    ):
        self.save_dir = save_dir
        
        # Three separate knowledge bases
        self.kb_manager = ComponentKB('manager', max_size_per_component)
        self.kb_worker = ComponentKB('worker', max_size_per_component)
        self.kb_reflector = ComponentKB('reflector', max_size_per_component)
        
        # Statistics
        self.stats = defaultdict(int)
    
    def add_insights(self, insights: List[Insight]):
        """Add a batch of insights to appropriate KBs"""
        for insight in insights:
            if insight.component == 'manager':
                self.kb_manager.add(insight)
                self.stats['manager_added'] += 1
            elif insight.component == 'worker':
                self.kb_worker.add(insight)
                self.stats['worker_added'] += 1
            elif insight.component == 'reflector':
                self.kb_reflector.add(insight)
                self.stats['reflector_added'] += 1
    
    def sample_for_distillation(
        self, 
        batch_size_per_component: int
    ) -> Dict[str, List[KBEntry]]:
        """
        Sample batches for knowledge distillation
        Returns a dict with keys: 'manager', 'worker', 'reflector'
        """
        return {
            'manager': self.kb_manager.sample(batch_size_per_component),
            'worker': self.kb_worker.sample(batch_size_per_component),
            'reflector': self.kb_reflector.sample(batch_size_per_component)
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get KB statistics"""
        return {
            'manager_size': self.kb_manager.size(),
            'worker_size': self.kb_worker.size(),
            'reflector_size': self.kb_reflector.size(),
            'total_size': self.kb_manager.size() + self.kb_worker.size() + self.kb_reflector.size(),
            **self.stats
        }
    
    def save_all(self, epoch: int):
        """Save all KBs"""
        import os
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.kb_manager.save(os.path.join(self.save_dir, f'kb_manager_epoch_{epoch}.pkl'))
        self.kb_worker.save(os.path.join(self.save_dir, f'kb_worker_epoch_{epoch}.pkl'))
        self.kb_reflector.save(os.path.join(self.save_dir, f'kb_reflector_epoch_{epoch}.pkl'))
        
        # Save statistics
        with open(os.path.join(self.save_dir, f'kb_stats_epoch_{epoch}.json'), 'w') as f:
            json.dump(self.get_statistics(), f, indent=2)
    
    def load_all(self, epoch: int):
        """Load all KBs"""
        import os
        
        self.kb_manager.load(os.path.join(self.save_dir, f'kb_manager_epoch_{epoch}.pkl'))
        self.kb_worker.load(os.path.join(self.save_dir, f'kb_worker_epoch_{epoch}.pkl'))
        self.kb_reflector.load(os.path.join(self.save_dir, f'kb_reflector_epoch_{epoch}.pkl'))
    
    def clear_all(self):
        """Clear all KBs (for testing)"""
        self.kb_manager.entries = []
        self.kb_worker.entries = []
        self.kb_reflector.entries = []
        self.stats = defaultdict(int)

