"""
Tests for the UnifiedMemoryManager.

Author: Ayi NEDJIMI
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch

from vram_swapper.memory_manager import UnifiedMemoryManager, MemoryBlock, MemorySnapshot


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mm():
    """Memory manager with small budgets for testing."""
    mgr = UnifiedMemoryManager(
        device="cpu",
        gpu_budget_mb=50,
        ram_budget_mb=100,
    )
    yield mgr
    mgr.shutdown()


# ---------------------------------------------------------------------------
# MemoryBlock
# ---------------------------------------------------------------------------

class TestMemoryBlock:
    def test_size_mb(self):
        block = MemoryBlock(block_id="b1", size_bytes=1024 * 1024, device="cpu")
        assert abs(block.size_mb - 1.0) < 0.01

    def test_defaults(self):
        block = MemoryBlock(block_id="b2", size_bytes=512, device="cuda:0")
        assert not block.is_free
        assert block.tensor_id is None


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------

class TestAllocation:
    def test_allocate_ram(self, mm):
        arr = mm.allocate_ram("t1", (100, 100), dtype=np.float32)
        assert arr.shape == (100, 100)
        assert mm.is_on_ram("t1")

    def test_allocate_ram_budget_exceeded(self, mm):
        # Try to allocate more than budget
        huge_shape = (100_000_000,)  # ~400 MB
        with pytest.raises(MemoryError):
            mm.allocate_ram("big", huge_shape, dtype=np.float32)

    def test_allocate_multiple(self, mm):
        mm.allocate_ram("t1", (100,))
        mm.allocate_ram("t2", (200,))
        assert mm.is_on_ram("t1")
        assert mm.is_on_ram("t2")


# ---------------------------------------------------------------------------
# Free
# ---------------------------------------------------------------------------

class TestFree:
    def test_free_ram_tensor(self, mm):
        mm.allocate_ram("t1", (100,))
        mm.free("t1")
        assert not mm.is_on_ram("t1")

    def test_free_nonexistent(self, mm):
        mm.free("nonexistent")  # should not raise

    def test_free_all(self, mm):
        mm.allocate_ram("t1", (100,))
        mm.allocate_ram("t2", (200,))
        mm.free_all()
        assert not mm.is_on_ram("t1")
        assert not mm.is_on_ram("t2")
        assert mm._total_ram_allocated == 0


# ---------------------------------------------------------------------------
# Tensor location
# ---------------------------------------------------------------------------

class TestLocation:
    def test_location_ram(self, mm):
        mm.allocate_ram("t1", (100,))
        assert mm.get_tensor_location("t1") == "ram"

    def test_location_none(self, mm):
        assert mm.get_tensor_location("nonexistent") is None


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

class TestStats:
    def test_stats_initial(self, mm):
        s = mm.stats()
        assert s["num_gpu_tensors"] == 0
        assert s["num_ram_tensors"] == 0
        assert s["transfer_count"] == 0

    def test_stats_after_allocation(self, mm):
        mm.allocate_ram("t1", (1000,), dtype=np.float16)
        s = mm.stats()
        assert s["num_ram_tensors"] == 1
        assert s["ram_allocated_mb"] > 0


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

class TestSnapshot:
    def test_snapshot(self, mm):
        snap = mm.snapshot()
        assert isinstance(snap, MemorySnapshot)
        assert snap.ram_total_mb > 0
        assert snap.timestamp > 0

    def test_multiple_snapshots(self, mm):
        s1 = mm.snapshot()
        mm.allocate_ram("t1", (1000,))
        s2 = mm.snapshot()
        assert s2.pool_allocated_mb >= 0


# ---------------------------------------------------------------------------
# Fragmentation
# ---------------------------------------------------------------------------

class TestFragmentation:
    def test_no_fragmentation_initially(self, mm):
        assert mm.fragmentation_ratio == 0.0

    def test_fragmentation_with_blocks(self, mm):
        mm.allocate_ram("t1", (100,))
        # Fragmentation should be 0 (no free blocks)
        assert mm.fragmentation_ratio == 0.0


# ---------------------------------------------------------------------------
# Block ID generation
# ---------------------------------------------------------------------------

class TestBlockId:
    def test_unique_ids(self, mm):
        ids = set()
        for _ in range(100):
            ids.add(mm._new_block_id())
        assert len(ids) == 100


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------

class TestRepr:
    def test_repr(self, mm):
        r = repr(mm)
        assert "UnifiedMemoryManager" in r
        assert "blocks=" in r
