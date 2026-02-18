"""
VRAM <-> RAM tensor swapper with intelligent eviction strategies,
prefetching, and monitoring.

Core component of the VRAMSwapper toolkit, extending KVortex
for production-grade memory management during LLM inference.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from vram_swapper.memory_manager import UnifiedMemoryManager
from vram_swapper.strategies import (
    EvictionStrategy,
    HybridStrategy,
    LRUStrategy,
    TensorMeta,
    create_strategy,
)

logger = logging.getLogger(__name__)


@dataclass
class SwapEvent:
    """Record of a single swap operation."""
    timestamp: float
    tensor_id: str
    direction: str  # "gpu_to_ram" or "ram_to_gpu"
    size_bytes: int
    elapsed_ms: float
    reason: str = ""


@dataclass
class SwapStats:
    """Aggregated swap statistics."""
    total_swaps: int = 0
    gpu_to_ram_count: int = 0
    ram_to_gpu_count: int = 0
    total_bytes_transferred: int = 0
    avg_swap_ms: float = 0.0
    peak_gpu_usage_mb: float = 0.0
    peak_ram_usage_mb: float = 0.0
    prefetch_hits: int = 0
    prefetch_misses: int = 0


class VRAMSwapper:
    """
    Intelligent VRAM <-> RAM swapper for LLM inference.

    Manages tensor placement between GPU and system RAM using
    configurable eviction strategies. Supports prefetching to
    reduce swap latency.

    Parameters
    ----------
    strategy : str or EvictionStrategy
        Eviction strategy: ``"lru"``, ``"lfu"``, ``"priority"``, ``"hybrid"``,
        or a custom ``EvictionStrategy`` instance.
    device : str
        CUDA device string.
    gpu_budget_mb : float
        VRAM budget in MB. 0 = auto-detect.
    ram_budget_mb : float
        RAM budget in MB. 0 = auto-detect.
    prefetch_enabled : bool
        Whether to enable background prefetching.
    prefetch_depth : int
        How many layers ahead to prefetch.
    """

    def __init__(
        self,
        strategy: str | EvictionStrategy = "lru",
        device: str = "cuda:0",
        gpu_budget_mb: float = 0,
        ram_budget_mb: float = 0,
        prefetch_enabled: bool = True,
        prefetch_depth: int = 2,
    ) -> None:
        # Strategy
        if isinstance(strategy, str):
            self._strategy = create_strategy(strategy)
        else:
            self._strategy = strategy

        # Memory manager
        self._mm = UnifiedMemoryManager(
            device=device,
            gpu_budget_mb=gpu_budget_mb,
            ram_budget_mb=ram_budget_mb,
        )
        self.device = device

        # Tensor metadata
        self._tensors: Dict[str, TensorMeta] = {}
        self._lock = threading.RLock()

        # Prefetching
        self._prefetch_enabled = prefetch_enabled
        self._prefetch_depth = prefetch_depth
        self._prefetch_queue: List[str] = []
        self._prefetch_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._access_history: List[str] = []

        # Events & stats
        self._events: List[SwapEvent] = []
        self._stats = SwapStats()
        self._start_time = time.time()

        # Callbacks
        self._on_swap_callback: Optional[Callable[[SwapEvent], None]] = None

        logger.info(
            "VRAMSwapper initialized: strategy=%s, device=%s, prefetch=%s",
            self._strategy.name, device, prefetch_enabled,
        )

        if prefetch_enabled:
            self._start_prefetch_thread()

    # ------------------------------------------------------------------
    # Tensor registration
    # ------------------------------------------------------------------

    def register_tensor(
        self,
        tensor_id: str,
        size_bytes: int,
        layer_index: int = -1,
        priority: int = 0,
        place_on_gpu: bool = True,
        tags: Optional[Set[str]] = None,
    ) -> None:
        """
        Register a tensor for managed swapping.

        Parameters
        ----------
        tensor_id : str
            Unique identifier for this tensor.
        size_bytes : int
            Size in bytes.
        layer_index : int
            Layer index in the model (-1 for non-layer tensors).
        priority : int
            Priority level (higher = prefer keeping on GPU).
        place_on_gpu : bool
            Whether to initially place on GPU.
        tags : set[str] or None
            Optional tags (e.g. ``{"attention", "layer_0"}``).
        """
        with self._lock:
            meta = TensorMeta(
                tensor_id=tensor_id,
                size_bytes=size_bytes,
                layer_index=layer_index,
                priority=priority,
                is_on_gpu=place_on_gpu,
                tags=tags or set(),
            )
            self._tensors[tensor_id] = meta
            self._strategy.on_insert(tensor_id, meta)
            logger.debug("Registered tensor %s (%.2f MB, prio=%d)", tensor_id, size_bytes / (1024**2), priority)

    # ------------------------------------------------------------------
    # Access & ensure on GPU
    # ------------------------------------------------------------------

    def ensure_on_gpu(self, tensor_id: str) -> None:
        """
        Ensure a tensor is on GPU, swapping it back from RAM if needed
        and evicting other tensors if necessary.
        """
        with self._lock:
            meta = self._tensors.get(tensor_id)
            if meta is None:
                raise KeyError(f"Unknown tensor: {tensor_id}")

            if meta.is_on_gpu:
                meta.touch()
                self._strategy.on_access(tensor_id, meta)
                self._access_history.append(tensor_id)
                return

            # Need to bring it back to GPU
            needed_bytes = meta.size_bytes
            gpu_free = self._mm._gpu_budget_bytes - self._mm._total_gpu_allocated

            # Evict if necessary
            if needed_bytes > gpu_free:
                self._evict_to_free(needed_bytes - gpu_free)

            # Transfer RAM -> GPU
            t0 = time.time()
            self._mm.ram_to_gpu(tensor_id)
            elapsed_ms = (time.time() - t0) * 1000.0

            meta.is_on_gpu = True
            meta.touch()
            self._strategy.on_access(tensor_id, meta)
            self._access_history.append(tensor_id)

            event = SwapEvent(
                timestamp=time.time(),
                tensor_id=tensor_id,
                direction="ram_to_gpu",
                size_bytes=meta.size_bytes,
                elapsed_ms=elapsed_ms,
                reason="ensure_on_gpu",
            )
            self._record_event(event)

    def ensure_batch_on_gpu(self, tensor_ids: List[str]) -> None:
        """Ensure multiple tensors are on GPU."""
        for tid in tensor_ids:
            self.ensure_on_gpu(tid)

    # ------------------------------------------------------------------
    # Manual offload
    # ------------------------------------------------------------------

    def offload_to_ram(self, tensor_id: str, reason: str = "manual") -> None:
        """Explicitly offload a tensor from GPU to RAM."""
        with self._lock:
            meta = self._tensors.get(tensor_id)
            if meta is None:
                raise KeyError(f"Unknown tensor: {tensor_id}")
            if not meta.is_on_gpu:
                return

            t0 = time.time()
            self._mm.gpu_to_ram(tensor_id)
            elapsed_ms = (time.time() - t0) * 1000.0

            meta.is_on_gpu = False
            self._strategy.on_evict(tensor_id)

            event = SwapEvent(
                timestamp=time.time(),
                tensor_id=tensor_id,
                direction="gpu_to_ram",
                size_bytes=meta.size_bytes,
                elapsed_ms=elapsed_ms,
                reason=reason,
            )
            self._record_event(event)

    def offload_layer(self, layer_index: int) -> int:
        """Offload all tensors belonging to a specific layer. Returns count."""
        count = 0
        with self._lock:
            for tid, meta in self._tensors.items():
                if meta.layer_index == layer_index and meta.is_on_gpu:
                    self.offload_to_ram(tid, reason=f"offload_layer_{layer_index}")
                    count += 1
        return count

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    def _evict_to_free(self, bytes_needed: int) -> None:
        """Use the strategy to evict tensors until enough space is freed."""
        gpu_candidates = {
            tid: meta for tid, meta in self._tensors.items()
            if meta.is_on_gpu
        }

        evict_ids = self._strategy.select_for_eviction(gpu_candidates, bytes_needed)
        if not evict_ids:
            logger.warning("No candidates for eviction but need %.2f MB", bytes_needed / (1024**2))
            return

        for tid in evict_ids:
            self.offload_to_ram(tid, reason="eviction")

    # ------------------------------------------------------------------
    # Prefetching
    # ------------------------------------------------------------------

    def _start_prefetch_thread(self) -> None:
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_loop, daemon=True, name="vram-prefetch"
        )
        self._prefetch_thread.start()

    def _prefetch_loop(self) -> None:
        while not self._stop_event.wait(timeout=0.1):
            try:
                self._do_prefetch()
            except Exception:
                logger.exception("Prefetch error")

    def _do_prefetch(self) -> None:
        """Predict next tensors to use and prefetch them to GPU."""
        with self._lock:
            if len(self._access_history) < 2:
                return

            recent = self._access_history[-1]
            meta = self._tensors.get(recent)
            if meta is None or meta.layer_index < 0:
                return

            # Prefetch tensors from the next N layers
            target_layers = set(
                range(meta.layer_index + 1, meta.layer_index + 1 + self._prefetch_depth)
            )

            for tid, tmeta in self._tensors.items():
                if tmeta.layer_index in target_layers and not tmeta.is_on_gpu:
                    try:
                        self.ensure_on_gpu(tid)
                        self._stats.prefetch_hits += 1
                    except (MemoryError, KeyError):
                        self._stats.prefetch_misses += 1

    def request_prefetch(self, tensor_ids: List[str]) -> None:
        """Manually request prefetch of specific tensors."""
        with self._lock:
            self._prefetch_queue.extend(tensor_ids)

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(self, event: SwapEvent) -> None:
        self._events.append(event)
        self._stats.total_swaps += 1
        self._stats.total_bytes_transferred += event.size_bytes

        if event.direction == "gpu_to_ram":
            self._stats.gpu_to_ram_count += 1
        else:
            self._stats.ram_to_gpu_count += 1

        total_ms = sum(e.elapsed_ms for e in self._events)
        self._stats.avg_swap_ms = total_ms / len(self._events)

        # Track peak usage
        gpu_used = self._mm._total_gpu_allocated / (1024 ** 2)
        ram_used = self._mm._total_ram_allocated / (1024 ** 2)
        self._stats.peak_gpu_usage_mb = max(self._stats.peak_gpu_usage_mb, gpu_used)
        self._stats.peak_ram_usage_mb = max(self._stats.peak_ram_usage_mb, ram_used)

        if self._on_swap_callback:
            self._on_swap_callback(event)

    # ------------------------------------------------------------------
    # Monitoring & stats
    # ------------------------------------------------------------------

    def set_swap_callback(self, callback: Callable[[SwapEvent], None]) -> None:
        """Set a callback invoked on every swap event."""
        self._on_swap_callback = callback

    def get_stats(self) -> Dict[str, Any]:
        """Return comprehensive swap statistics."""
        with self._lock:
            gpu_tensors = sum(1 for m in self._tensors.values() if m.is_on_gpu)
            ram_tensors = sum(1 for m in self._tensors.values() if not m.is_on_gpu)

            return {
                "strategy": self._strategy.name,
                "uptime_seconds": round(time.time() - self._start_time, 1),
                "total_tensors": len(self._tensors),
                "gpu_tensors": gpu_tensors,
                "ram_tensors": ram_tensors,
                "total_swaps": self._stats.total_swaps,
                "gpu_to_ram": self._stats.gpu_to_ram_count,
                "ram_to_gpu": self._stats.ram_to_gpu_count,
                "total_transferred_gb": round(
                    self._stats.total_bytes_transferred / (1024 ** 3), 3
                ),
                "avg_swap_ms": round(self._stats.avg_swap_ms, 2),
                "peak_gpu_mb": round(self._stats.peak_gpu_usage_mb, 1),
                "peak_ram_mb": round(self._stats.peak_ram_usage_mb, 1),
                "prefetch_hits": self._stats.prefetch_hits,
                "prefetch_misses": self._stats.prefetch_misses,
                "memory_manager": self._mm.stats(),
            }

    def get_tensor_map(self) -> Dict[str, Dict[str, Any]]:
        """Return location and metadata for all managed tensors."""
        with self._lock:
            result = {}
            for tid, meta in self._tensors.items():
                result[tid] = {
                    "location": "gpu" if meta.is_on_gpu else "ram",
                    "size_mb": round(meta.size_bytes / (1024 ** 2), 2),
                    "layer_index": meta.layer_index,
                    "priority": meta.priority,
                    "access_count": meta.access_count,
                    "last_access": meta.last_access_time,
                }
            return result

    def get_swap_history(self, last_n: int = 50) -> List[Dict[str, Any]]:
        """Return recent swap events."""
        events = self._events[-last_n:]
        return [
            {
                "timestamp": e.timestamp,
                "tensor_id": e.tensor_id,
                "direction": e.direction,
                "size_mb": round(e.size_bytes / (1024 ** 2), 2),
                "elapsed_ms": round(e.elapsed_ms, 2),
                "reason": e.reason,
            }
            for e in events
        ]

    # ------------------------------------------------------------------
    # Strategy management
    # ------------------------------------------------------------------

    def change_strategy(self, strategy: str | EvictionStrategy) -> None:
        """Change the eviction strategy at runtime."""
        with self._lock:
            if isinstance(strategy, str):
                new_strategy = create_strategy(strategy)
            else:
                new_strategy = strategy

            # Re-register all tensors with the new strategy
            for tid, meta in self._tensors.items():
                new_strategy.on_insert(tid, meta)

            self._strategy = new_strategy
            logger.info("Strategy changed to %s", self._strategy.name)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Gracefully shut down the swapper."""
        self._stop_event.set()
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=5.0)
        self._mm.shutdown()
        logger.info(
            "VRAMSwapper shutdown. Stats: %d swaps, %.2f GB transferred",
            self._stats.total_swaps,
            self._stats.total_bytes_transferred / (1024 ** 3),
        )

    def __repr__(self) -> str:
        with self._lock:
            gpu_count = sum(1 for m in self._tensors.values() if m.is_on_gpu)
            ram_count = len(self._tensors) - gpu_count
        return (
            f"VRAMSwapper(strategy={self._strategy.name}, "
            f"gpu={gpu_count}, ram={ram_count}, swaps={self._stats.total_swaps})"
        )
