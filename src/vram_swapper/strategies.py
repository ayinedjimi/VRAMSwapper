"""
Eviction strategies for VRAM <-> RAM tensor swapping.

Implements LRU, LFU, Priority-based, and Hybrid strategies
for deciding which tensors to offload from GPU to system RAM.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass
class TensorMeta:
    """Metadata tracked per tensor for eviction decisions."""

    tensor_id: str
    size_bytes: int
    layer_index: int = -1
    priority: int = 0  # higher = more important, keep in VRAM
    last_access_time: float = field(default_factory=time.time)
    access_count: int = 0
    creation_time: float = field(default_factory=time.time)
    is_on_gpu: bool = True
    tags: Set[str] = field(default_factory=set)

    def touch(self) -> None:
        """Record an access event."""
        self.last_access_time = time.time()
        self.access_count += 1


class EvictionStrategy(ABC):
    """Abstract base class for VRAM eviction strategies."""

    @abstractmethod
    def select_for_eviction(
        self,
        candidates: Dict[str, TensorMeta],
        bytes_needed: int,
    ) -> List[str]:
        """
        Select tensor IDs to evict from VRAM.

        Parameters
        ----------
        candidates : dict[str, TensorMeta]
            Tensors currently on GPU, keyed by tensor_id.
        bytes_needed : int
            Minimum bytes to free.

        Returns
        -------
        list[str]
            Ordered list of tensor IDs to evict.
        """
        ...

    @abstractmethod
    def on_access(self, tensor_id: str, meta: TensorMeta) -> None:
        """Notify the strategy that a tensor was accessed."""
        ...

    @abstractmethod
    def on_insert(self, tensor_id: str, meta: TensorMeta) -> None:
        """Notify the strategy that a tensor was placed on GPU."""
        ...

    @abstractmethod
    def on_evict(self, tensor_id: str) -> None:
        """Notify the strategy that a tensor was evicted."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class LRUStrategy(EvictionStrategy):
    """
    Least Recently Used eviction strategy.

    Evicts the tensor that has not been accessed for the longest time.
    Simple and effective for workloads with temporal locality.
    """

    def __init__(self) -> None:
        self._order: OrderedDict[str, float] = OrderedDict()

    @property
    def name(self) -> str:
        return "LRU"

    def select_for_eviction(
        self, candidates: Dict[str, TensorMeta], bytes_needed: int
    ) -> List[str]:
        evict_list: List[str] = []
        freed = 0
        # Iterate from oldest (front) to newest
        for tid in list(self._order.keys()):
            if freed >= bytes_needed:
                break
            if tid in candidates and candidates[tid].is_on_gpu:
                evict_list.append(tid)
                freed += candidates[tid].size_bytes
        return evict_list

    def on_access(self, tensor_id: str, meta: TensorMeta) -> None:
        if tensor_id in self._order:
            self._order.move_to_end(tensor_id)
        else:
            self._order[tensor_id] = time.time()

    def on_insert(self, tensor_id: str, meta: TensorMeta) -> None:
        self._order[tensor_id] = time.time()
        self._order.move_to_end(tensor_id)

    def on_evict(self, tensor_id: str) -> None:
        self._order.pop(tensor_id, None)


class LFUStrategy(EvictionStrategy):
    """
    Least Frequently Used eviction strategy.

    Evicts the tensor with the fewest accesses. Breaks ties by
    evicting the least recently used among equally-frequent tensors.
    """

    def __init__(self) -> None:
        self._freq: Dict[str, int] = defaultdict(int)
        self._last_access: Dict[str, float] = {}

    @property
    def name(self) -> str:
        return "LFU"

    def select_for_eviction(
        self, candidates: Dict[str, TensorMeta], bytes_needed: int
    ) -> List[str]:
        gpu_tensors = [
            (tid, self._freq.get(tid, 0), self._last_access.get(tid, 0.0))
            for tid, m in candidates.items()
            if m.is_on_gpu
        ]
        # Sort by frequency ascending, then by last access ascending (oldest first)
        gpu_tensors.sort(key=lambda x: (x[1], x[2]))

        evict_list: List[str] = []
        freed = 0
        for tid, freq, _la in gpu_tensors:
            if freed >= bytes_needed:
                break
            evict_list.append(tid)
            freed += candidates[tid].size_bytes
        return evict_list

    def on_access(self, tensor_id: str, meta: TensorMeta) -> None:
        self._freq[tensor_id] += 1
        self._last_access[tensor_id] = time.time()

    def on_insert(self, tensor_id: str, meta: TensorMeta) -> None:
        if tensor_id not in self._freq:
            self._freq[tensor_id] = 0
        self._last_access[tensor_id] = time.time()

    def on_evict(self, tensor_id: str) -> None:
        # Keep frequency info for future re-insertion decisions
        pass


class PriorityStrategy(EvictionStrategy):
    """
    Priority-based eviction strategy.

    Keeps high-priority tensors (e.g. attention layers, embeddings) on
    GPU and evicts low-priority tensors first. Priority is assigned per
    tensor via ``TensorMeta.priority``.

    Priority levels (default convention):
    - 0: Generic / intermediate activations (evict first)
    - 1: MLP layers
    - 2: Attention layers
    - 3: Embeddings / LM head (evict last)
    """

    def __init__(self) -> None:
        self._priorities: Dict[str, int] = {}
        self._last_access: Dict[str, float] = {}

    @property
    def name(self) -> str:
        return "Priority"

    def select_for_eviction(
        self, candidates: Dict[str, TensorMeta], bytes_needed: int
    ) -> List[str]:
        gpu_tensors = [
            (tid, self._priorities.get(tid, 0), self._last_access.get(tid, 0.0))
            for tid, m in candidates.items()
            if m.is_on_gpu
        ]
        # Sort by priority ascending (lowest first), then by last access
        gpu_tensors.sort(key=lambda x: (x[1], x[2]))

        evict_list: List[str] = []
        freed = 0
        for tid, _prio, _la in gpu_tensors:
            if freed >= bytes_needed:
                break
            evict_list.append(tid)
            freed += candidates[tid].size_bytes
        return evict_list

    def on_access(self, tensor_id: str, meta: TensorMeta) -> None:
        self._last_access[tensor_id] = time.time()

    def on_insert(self, tensor_id: str, meta: TensorMeta) -> None:
        self._priorities[tensor_id] = meta.priority
        self._last_access[tensor_id] = time.time()

    def on_evict(self, tensor_id: str) -> None:
        pass

    def set_priority(self, tensor_id: str, priority: int) -> None:
        """Manually update the priority of a tensor."""
        self._priorities[tensor_id] = priority


class HybridStrategy(EvictionStrategy):
    """
    Hybrid eviction strategy combining LRU, LFU, and Priority.

    Computes a composite score for each tensor:

        score = w_freq * norm_freq + w_recency * norm_recency + w_priority * norm_priority

    Lower composite score => evict first.

    Parameters
    ----------
    weight_frequency : float
        Weight for access frequency (higher = prefer keeping frequent tensors).
    weight_recency : float
        Weight for recency (higher = prefer keeping recently used tensors).
    weight_priority : float
        Weight for explicit priority.
    """

    def __init__(
        self,
        weight_frequency: float = 0.3,
        weight_recency: float = 0.4,
        weight_priority: float = 0.3,
    ) -> None:
        self._w_freq = weight_frequency
        self._w_rec = weight_recency
        self._w_prio = weight_priority
        self._freq: Dict[str, int] = defaultdict(int)
        self._last_access: Dict[str, float] = {}
        self._priorities: Dict[str, int] = {}

    @property
    def name(self) -> str:
        return "Hybrid"

    def select_for_eviction(
        self, candidates: Dict[str, TensorMeta], bytes_needed: int
    ) -> List[str]:
        gpu_tensors = {
            tid: m for tid, m in candidates.items() if m.is_on_gpu
        }
        if not gpu_tensors:
            return []

        # Collect raw values
        freqs = {tid: self._freq.get(tid, 0) for tid in gpu_tensors}
        accesses = {tid: self._last_access.get(tid, 0.0) for tid in gpu_tensors}
        prios = {tid: self._priorities.get(tid, 0) for tid in gpu_tensors}

        # Normalize to [0, 1]
        max_freq = max(freqs.values()) or 1
        now = time.time()
        max_age = max((now - t) for t in accesses.values()) or 1.0
        max_prio = max(prios.values()) or 1

        scores: Dict[str, float] = {}
        for tid in gpu_tensors:
            norm_freq = freqs[tid] / max_freq
            norm_recency = 1.0 - ((now - accesses[tid]) / max_age)  # 1 = most recent
            norm_prio = prios[tid] / max_prio
            scores[tid] = (
                self._w_freq * norm_freq
                + self._w_rec * norm_recency
                + self._w_prio * norm_prio
            )

        # Sort ascending (lowest score = evict first)
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x])

        evict_list: List[str] = []
        freed = 0
        for tid in sorted_ids:
            if freed >= bytes_needed:
                break
            evict_list.append(tid)
            freed += gpu_tensors[tid].size_bytes
        return evict_list

    def on_access(self, tensor_id: str, meta: TensorMeta) -> None:
        self._freq[tensor_id] += 1
        self._last_access[tensor_id] = time.time()

    def on_insert(self, tensor_id: str, meta: TensorMeta) -> None:
        if tensor_id not in self._freq:
            self._freq[tensor_id] = 0
        self._last_access[tensor_id] = time.time()
        self._priorities[tensor_id] = meta.priority

    def on_evict(self, tensor_id: str) -> None:
        pass

    def set_weights(
        self,
        frequency: Optional[float] = None,
        recency: Optional[float] = None,
        priority: Optional[float] = None,
    ) -> None:
        """Dynamically adjust strategy weights."""
        if frequency is not None:
            self._w_freq = frequency
        if recency is not None:
            self._w_rec = recency
        if priority is not None:
            self._w_prio = priority
        logger.info(
            "Hybrid weights updated: freq=%.2f, rec=%.2f, prio=%.2f",
            self._w_freq, self._w_rec, self._w_prio,
        )


def create_strategy(name: str, **kwargs: Any) -> EvictionStrategy:
    """Factory function for creating eviction strategies by name."""
    strategies = {
        "lru": LRUStrategy,
        "lfu": LFUStrategy,
        "priority": PriorityStrategy,
        "hybrid": HybridStrategy,
    }
    name_lower = name.lower()
    if name_lower not in strategies:
        raise ValueError(f"Unknown strategy: {name}. Options: {list(strategies.keys())}")
    return strategies[name_lower](**kwargs)
