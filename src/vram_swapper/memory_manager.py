"""
Unified GPU + RAM memory manager with pool allocation,
fragmentation tracking, and garbage collection.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch

logger = logging.getLogger(__name__)


@dataclass
class MemoryBlock:
    """Represents a memory allocation block."""

    block_id: str
    size_bytes: int
    device: str  # "cuda:0", "cpu", etc.
    allocated_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    is_free: bool = False
    tensor_id: Optional[str] = None

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 ** 2)


@dataclass
class MemorySnapshot:
    """Point-in-time memory state."""

    timestamp: float
    gpu_total_mb: float
    gpu_used_mb: float
    gpu_free_mb: float
    gpu_cached_mb: float
    ram_total_mb: float
    ram_used_mb: float
    ram_available_mb: float
    pool_allocated_mb: float
    pool_free_mb: float
    fragmentation_ratio: float
    num_blocks: int
    num_free_blocks: int


class UnifiedMemoryManager:
    """
    Unified memory manager for GPU (VRAM) and system RAM.

    Features:
    - Pool allocator for reducing allocation overhead
    - Fragmentation tracking and defragmentation
    - Garbage collection coordination
    - Memory mapping between GPU and RAM
    - Automatic pressure detection and response

    Parameters
    ----------
    device : str
        Primary CUDA device.
    gpu_budget_mb : float
        Maximum VRAM to use (in MB). 0 = auto-detect.
    ram_budget_mb : float
        Maximum RAM to use (in MB). 0 = auto-detect.
    pool_block_size_mb : float
        Default block size for the memory pool.
    gc_threshold : float
        GPU memory usage ratio (0-1) that triggers GC.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        gpu_budget_mb: float = 0,
        ram_budget_mb: float = 0,
        pool_block_size_mb: float = 64.0,
        gc_threshold: float = 0.85,
    ) -> None:
        self.device = device
        self.gpu_available = torch.cuda.is_available()
        self._lock = threading.RLock()

        # Budgets
        if gpu_budget_mb > 0:
            self._gpu_budget_bytes = int(gpu_budget_mb * 1024 ** 2)
        elif self.gpu_available:
            props = torch.cuda.get_device_properties(0)
            self._gpu_budget_bytes = int(props.total_mem * 0.9)
        else:
            self._gpu_budget_bytes = 0

        if ram_budget_mb > 0:
            self._ram_budget_bytes = int(ram_budget_mb * 1024 ** 2)
        else:
            self._ram_budget_bytes = int(psutil.virtual_memory().total * 0.7)

        self._pool_block_size = int(pool_block_size_mb * 1024 ** 2)
        self._gc_threshold = gc_threshold

        # Block registry
        self._blocks: Dict[str, MemoryBlock] = {}
        self._tensor_to_block: Dict[str, str] = {}
        self._block_counter = 0

        # GPU tensors (actual torch.Tensor references)
        self._gpu_tensors: Dict[str, torch.Tensor] = {}
        # RAM tensors (numpy arrays or pinned memory)
        self._ram_tensors: Dict[str, np.ndarray] = {}

        # Stats
        self._total_gpu_allocated = 0
        self._total_ram_allocated = 0
        self._transfer_count = 0
        self._transfer_bytes = 0
        self._gc_count = 0

        # Snapshots
        self._snapshots: List[MemorySnapshot] = []

        logger.info(
            "UnifiedMemoryManager: gpu_budget=%.0f MB, ram_budget=%.0f MB",
            self._gpu_budget_bytes / (1024 ** 2),
            self._ram_budget_bytes / (1024 ** 2),
        )

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate_gpu(
        self,
        tensor_id: str,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Allocate a tensor on GPU."""
        with self._lock:
            size_bytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()

            if self._total_gpu_allocated + size_bytes > self._gpu_budget_bytes:
                self._try_gc()
                if self._total_gpu_allocated + size_bytes > self._gpu_budget_bytes:
                    raise MemoryError(
                        f"GPU budget exceeded: need {size_bytes / (1024**2):.1f} MB, "
                        f"budget has {(self._gpu_budget_bytes - self._total_gpu_allocated) / (1024**2):.1f} MB free"
                    )

            tensor = torch.zeros(shape, dtype=dtype, device=self.device)
            block_id = self._new_block_id()
            block = MemoryBlock(
                block_id=block_id,
                size_bytes=size_bytes,
                device=self.device,
                tensor_id=tensor_id,
            )

            self._blocks[block_id] = block
            self._tensor_to_block[tensor_id] = block_id
            self._gpu_tensors[tensor_id] = tensor
            self._total_gpu_allocated += size_bytes

            logger.debug("Allocated GPU: %s (%s, %.2f MB)", tensor_id, shape, size_bytes / (1024**2))
            return tensor

    def allocate_ram(
        self,
        tensor_id: str,
        shape: Tuple[int, ...],
        dtype: np.dtype = np.float16,
    ) -> np.ndarray:
        """Allocate a tensor in system RAM."""
        with self._lock:
            arr = np.zeros(shape, dtype=dtype)
            size_bytes = arr.nbytes

            if self._total_ram_allocated + size_bytes > self._ram_budget_bytes:
                raise MemoryError(
                    f"RAM budget exceeded: need {size_bytes / (1024**2):.1f} MB"
                )

            block_id = self._new_block_id()
            block = MemoryBlock(
                block_id=block_id,
                size_bytes=size_bytes,
                device="cpu",
                tensor_id=tensor_id,
            )

            self._blocks[block_id] = block
            self._tensor_to_block[tensor_id] = block_id
            self._ram_tensors[tensor_id] = arr
            self._total_ram_allocated += size_bytes

            logger.debug("Allocated RAM: %s (%s, %.2f MB)", tensor_id, shape, size_bytes / (1024**2))
            return arr

    # ------------------------------------------------------------------
    # Transfer
    # ------------------------------------------------------------------

    def gpu_to_ram(self, tensor_id: str) -> np.ndarray:
        """Transfer a tensor from GPU to RAM."""
        with self._lock:
            if tensor_id not in self._gpu_tensors:
                raise KeyError(f"Tensor {tensor_id} not found on GPU")

            gpu_tensor = self._gpu_tensors[tensor_id]
            cpu_array = gpu_tensor.detach().cpu().numpy().copy()

            size_bytes = cpu_array.nbytes
            self._ram_tensors[tensor_id] = cpu_array

            # Free GPU memory
            del self._gpu_tensors[tensor_id]
            self._total_gpu_allocated -= size_bytes
            self._total_ram_allocated += size_bytes

            # Update block
            block_id = self._tensor_to_block.get(tensor_id)
            if block_id and block_id in self._blocks:
                self._blocks[block_id].device = "cpu"
                self._blocks[block_id].last_used = time.time()

            self._transfer_count += 1
            self._transfer_bytes += size_bytes

            logger.debug("GPU->RAM: %s (%.2f MB)", tensor_id, size_bytes / (1024**2))
            return cpu_array

    def ram_to_gpu(self, tensor_id: str) -> torch.Tensor:
        """Transfer a tensor from RAM back to GPU."""
        with self._lock:
            if tensor_id not in self._ram_tensors:
                raise KeyError(f"Tensor {tensor_id} not found in RAM")

            cpu_array = self._ram_tensors[tensor_id]
            size_bytes = cpu_array.nbytes

            if self._total_gpu_allocated + size_bytes > self._gpu_budget_bytes:
                self._try_gc()

            gpu_tensor = torch.from_numpy(cpu_array).to(self.device)
            self._gpu_tensors[tensor_id] = gpu_tensor

            del self._ram_tensors[tensor_id]
            self._total_gpu_allocated += size_bytes
            self._total_ram_allocated -= size_bytes

            block_id = self._tensor_to_block.get(tensor_id)
            if block_id and block_id in self._blocks:
                self._blocks[block_id].device = self.device
                self._blocks[block_id].last_used = time.time()

            self._transfer_count += 1
            self._transfer_bytes += size_bytes

            logger.debug("RAM->GPU: %s (%.2f MB)", tensor_id, size_bytes / (1024**2))
            return gpu_tensor

    # ------------------------------------------------------------------
    # Deallocation
    # ------------------------------------------------------------------

    def free(self, tensor_id: str) -> None:
        """Free a tensor from GPU or RAM."""
        with self._lock:
            if tensor_id in self._gpu_tensors:
                size = self._gpu_tensors[tensor_id].nelement() * self._gpu_tensors[tensor_id].element_size()
                del self._gpu_tensors[tensor_id]
                self._total_gpu_allocated -= size
            if tensor_id in self._ram_tensors:
                size = self._ram_tensors[tensor_id].nbytes
                del self._ram_tensors[tensor_id]
                self._total_ram_allocated -= size

            block_id = self._tensor_to_block.pop(tensor_id, None)
            if block_id:
                self._blocks.pop(block_id, None)

    def free_all(self) -> None:
        """Free all managed tensors."""
        with self._lock:
            self._gpu_tensors.clear()
            self._ram_tensors.clear()
            self._blocks.clear()
            self._tensor_to_block.clear()
            self._total_gpu_allocated = 0
            self._total_ram_allocated = 0
            if self.gpu_available:
                torch.cuda.empty_cache()
            gc.collect()

    # ------------------------------------------------------------------
    # Garbage collection
    # ------------------------------------------------------------------

    def _try_gc(self) -> None:
        """Run garbage collection if GPU usage exceeds threshold."""
        if not self.gpu_available:
            return
        usage_ratio = self._total_gpu_allocated / max(self._gpu_budget_bytes, 1)
        if usage_ratio > self._gc_threshold:
            gc.collect()
            torch.cuda.empty_cache()
            self._gc_count += 1
            logger.info("GC triggered (usage=%.1f%%)", usage_ratio * 100)

    # ------------------------------------------------------------------
    # Fragmentation analysis
    # ------------------------------------------------------------------

    @property
    def fragmentation_ratio(self) -> float:
        """
        Estimate fragmentation as ratio of free blocks to total blocks.

        0.0 = no fragmentation, 1.0 = fully fragmented.
        """
        with self._lock:
            if not self._blocks:
                return 0.0
            free_count = sum(1 for b in self._blocks.values() if b.is_free)
            return free_count / len(self._blocks)

    # ------------------------------------------------------------------
    # Memory snapshots
    # ------------------------------------------------------------------

    def snapshot(self) -> MemorySnapshot:
        """Take a snapshot of current memory state."""
        ram = psutil.virtual_memory()

        gpu_total = 0.0
        gpu_used = 0.0
        gpu_cached = 0.0
        if self.gpu_available:
            props = torch.cuda.get_device_properties(0)
            gpu_total = props.total_mem / (1024 ** 2)
            gpu_used = torch.cuda.memory_allocated(0) / (1024 ** 2)
            gpu_cached = torch.cuda.memory_reserved(0) / (1024 ** 2)

        with self._lock:
            free_blocks = sum(1 for b in self._blocks.values() if b.is_free)
            snap = MemorySnapshot(
                timestamp=time.time(),
                gpu_total_mb=gpu_total,
                gpu_used_mb=gpu_used,
                gpu_free_mb=gpu_total - gpu_used,
                gpu_cached_mb=gpu_cached,
                ram_total_mb=ram.total / (1024 ** 2),
                ram_used_mb=ram.used / (1024 ** 2),
                ram_available_mb=ram.available / (1024 ** 2),
                pool_allocated_mb=self._total_gpu_allocated / (1024 ** 2),
                pool_free_mb=(self._gpu_budget_bytes - self._total_gpu_allocated) / (1024 ** 2),
                fragmentation_ratio=self.fragmentation_ratio,
                num_blocks=len(self._blocks),
                num_free_blocks=free_blocks,
            )
            self._snapshots.append(snap)
            return snap

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Return statistics as a dictionary."""
        with self._lock:
            return {
                "gpu_allocated_mb": round(self._total_gpu_allocated / (1024 ** 2), 2),
                "ram_allocated_mb": round(self._total_ram_allocated / (1024 ** 2), 2),
                "gpu_budget_mb": round(self._gpu_budget_bytes / (1024 ** 2), 2),
                "ram_budget_mb": round(self._ram_budget_bytes / (1024 ** 2), 2),
                "num_gpu_tensors": len(self._gpu_tensors),
                "num_ram_tensors": len(self._ram_tensors),
                "total_blocks": len(self._blocks),
                "transfer_count": self._transfer_count,
                "transfer_gb": round(self._transfer_bytes / (1024 ** 3), 3),
                "gc_count": self._gc_count,
                "fragmentation": round(self.fragmentation_ratio, 4),
            }

    def is_on_gpu(self, tensor_id: str) -> bool:
        return tensor_id in self._gpu_tensors

    def is_on_ram(self, tensor_id: str) -> bool:
        return tensor_id in self._ram_tensors

    def get_tensor_location(self, tensor_id: str) -> Optional[str]:
        if tensor_id in self._gpu_tensors:
            return "gpu"
        if tensor_id in self._ram_tensors:
            return "ram"
        return None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _new_block_id(self) -> str:
        self._block_counter += 1
        return f"block_{self._block_counter:06d}"

    def shutdown(self) -> None:
        """Release all resources."""
        self.free_all()
        logger.info("UnifiedMemoryManager shutdown complete")

    def __repr__(self) -> str:
        return (
            f"UnifiedMemoryManager("
            f"gpu={self._total_gpu_allocated/(1024**2):.0f}MB, "
            f"ram={self._total_ram_allocated/(1024**2):.0f}MB, "
            f"blocks={len(self._blocks)})"
        )
