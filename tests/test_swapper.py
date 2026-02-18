"""
Tests for the VRAMSwapper core component.

Author: Ayi NEDJIMI
"""

from __future__ import annotations

import time
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vram_swapper.swapper import VRAMSwapper, SwapEvent, SwapStats
from vram_swapper.strategies import (
    LRUStrategy,
    LFUStrategy,
    PriorityStrategy,
    HybridStrategy,
    TensorMeta,
    create_strategy,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def swapper():
    s = VRAMSwapper(
        strategy="lru",
        device="cpu",
        gpu_budget_mb=100,
        ram_budget_mb=200,
        prefetch_enabled=False,
    )
    yield s
    s.shutdown()


@pytest.fixture
def swapper_with_tensors(swapper):
    """Swapper with several registered tensors and allocated GPU memory."""
    for i in range(5):
        tid = f"tensor_{i}"
        size = 1 * 1024 * 1024  # 1 MB
        swapper.register_tensor(tid, size, layer_index=i, priority=i)
        # Allocate actual memory
        swapper._mm.allocate_gpu(tid, (size // 2,), dtype=torch.float16)
    return swapper


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

class TestRegistration:
    def test_register_tensor(self, swapper):
        swapper.register_tensor("t1", 1024, layer_index=0, priority=1)
        assert "t1" in swapper._tensors
        assert swapper._tensors["t1"].size_bytes == 1024
        assert swapper._tensors["t1"].priority == 1

    def test_register_with_tags(self, swapper):
        swapper.register_tensor("t2", 512, tags={"attention", "layer_0"})
        assert "attention" in swapper._tensors["t2"].tags

    def test_multiple_registrations(self, swapper):
        for i in range(10):
            swapper.register_tensor(f"t_{i}", 100 * (i + 1))
        assert len(swapper._tensors) == 10


# ---------------------------------------------------------------------------
# Ensure on GPU / offload
# ---------------------------------------------------------------------------

class TestSwapOperations:
    def test_ensure_already_on_gpu(self, swapper_with_tensors):
        swapper_with_tensors.ensure_on_gpu("tensor_0")
        # Should not generate a swap event (already on GPU)
        assert swapper_with_tensors._tensors["tensor_0"].is_on_gpu

    def test_offload_to_ram(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_0")
        assert not swapper_with_tensors._tensors["tensor_0"].is_on_gpu
        assert swapper_with_tensors._mm.is_on_ram("tensor_0")

    def test_offload_and_restore(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_0")
        assert not swapper_with_tensors._tensors["tensor_0"].is_on_gpu
        swapper_with_tensors.ensure_on_gpu("tensor_0")
        assert swapper_with_tensors._tensors["tensor_0"].is_on_gpu

    def test_offload_unknown_tensor(self, swapper):
        with pytest.raises(KeyError):
            swapper.offload_to_ram("nonexistent")

    def test_ensure_unknown_tensor(self, swapper):
        with pytest.raises(KeyError):
            swapper.ensure_on_gpu("nonexistent")

    def test_offload_layer(self, swapper_with_tensors):
        count = swapper_with_tensors.offload_layer(0)
        assert count == 1
        assert not swapper_with_tensors._tensors["tensor_0"].is_on_gpu

    def test_ensure_batch(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_0")
        swapper_with_tensors.offload_to_ram("tensor_1")
        swapper_with_tensors.ensure_batch_on_gpu(["tensor_0", "tensor_1"])
        assert swapper_with_tensors._tensors["tensor_0"].is_on_gpu
        assert swapper_with_tensors._tensors["tensor_1"].is_on_gpu


# ---------------------------------------------------------------------------
# Swap events & stats
# ---------------------------------------------------------------------------

class TestSwapEvents:
    def test_events_recorded(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_0")
        assert len(swapper_with_tensors._events) >= 1
        event = swapper_with_tensors._events[-1]
        assert event.direction == "gpu_to_ram"
        assert event.tensor_id == "tensor_0"

    def test_stats_updated(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_0")
        stats = swapper_with_tensors.get_stats()
        assert stats["total_swaps"] >= 1
        assert stats["gpu_to_ram"] >= 1

    def test_swap_callback(self, swapper_with_tensors):
        events_received: List[SwapEvent] = []
        swapper_with_tensors.set_swap_callback(lambda e: events_received.append(e))
        swapper_with_tensors.offload_to_ram("tensor_0")
        assert len(events_received) == 1

    def test_swap_history(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_0")
        history = swapper_with_tensors.get_swap_history()
        assert len(history) >= 1
        assert "direction" in history[0]


# ---------------------------------------------------------------------------
# Strategy integration
# ---------------------------------------------------------------------------

class TestStrategyIntegration:
    def test_change_strategy(self, swapper_with_tensors):
        swapper_with_tensors.change_strategy("lfu")
        assert swapper_with_tensors._strategy.name == "LFU"

    def test_change_to_hybrid(self, swapper_with_tensors):
        swapper_with_tensors.change_strategy("hybrid")
        assert swapper_with_tensors._strategy.name == "Hybrid"

    def test_change_to_priority(self, swapper_with_tensors):
        swapper_with_tensors.change_strategy("priority")
        assert swapper_with_tensors._strategy.name == "Priority"

    def test_change_to_custom(self, swapper_with_tensors):
        custom = LRUStrategy()
        swapper_with_tensors.change_strategy(custom)
        assert swapper_with_tensors._strategy is custom


# ---------------------------------------------------------------------------
# Tensor map
# ---------------------------------------------------------------------------

class TestTensorMap:
    def test_tensor_map(self, swapper_with_tensors):
        tmap = swapper_with_tensors.get_tensor_map()
        assert len(tmap) == 5
        assert tmap["tensor_0"]["location"] == "gpu"

    def test_tensor_map_after_offload(self, swapper_with_tensors):
        swapper_with_tensors.offload_to_ram("tensor_2")
        tmap = swapper_with_tensors.get_tensor_map()
        assert tmap["tensor_2"]["location"] == "ram"


# ---------------------------------------------------------------------------
# Strategies unit tests
# ---------------------------------------------------------------------------

class TestLRUStrategy:
    def test_evicts_oldest(self):
        strategy = LRUStrategy()
        metas = {}
        for i in range(3):
            tid = f"t{i}"
            m = TensorMeta(tensor_id=tid, size_bytes=100, is_on_gpu=True)
            metas[tid] = m
            strategy.on_insert(tid, m)
            time.sleep(0.01)

        evict = strategy.select_for_eviction(metas, 100)
        assert evict[0] == "t0"  # oldest

    def test_access_prevents_eviction(self):
        strategy = LRUStrategy()
        metas = {}
        for i in range(3):
            tid = f"t{i}"
            m = TensorMeta(tensor_id=tid, size_bytes=100, is_on_gpu=True)
            metas[tid] = m
            strategy.on_insert(tid, m)

        strategy.on_access("t0", metas["t0"])
        evict = strategy.select_for_eviction(metas, 100)
        assert evict[0] == "t1"


class TestLFUStrategy:
    def test_evicts_least_frequent(self):
        strategy = LFUStrategy()
        metas = {}
        for i in range(3):
            tid = f"t{i}"
            m = TensorMeta(tensor_id=tid, size_bytes=100, is_on_gpu=True)
            metas[tid] = m
            strategy.on_insert(tid, m)

        # Access t1 and t2 more
        for _ in range(5):
            strategy.on_access("t1", metas["t1"])
            strategy.on_access("t2", metas["t2"])

        evict = strategy.select_for_eviction(metas, 100)
        assert evict[0] == "t0"


class TestPriorityStrategy:
    def test_evicts_lowest_priority(self):
        strategy = PriorityStrategy()
        metas = {}
        for i, prio in enumerate([0, 2, 1]):
            tid = f"t{i}"
            m = TensorMeta(tensor_id=tid, size_bytes=100, priority=prio, is_on_gpu=True)
            metas[tid] = m
            strategy.on_insert(tid, m)

        evict = strategy.select_for_eviction(metas, 100)
        assert evict[0] == "t0"  # priority=0


class TestHybridStrategy:
    def test_composite_score(self):
        strategy = HybridStrategy()
        metas = {}
        for i in range(3):
            m = TensorMeta(
                tensor_id=f"t{i}", size_bytes=100,
                priority=i, is_on_gpu=True,
            )
            metas[f"t{i}"] = m
            strategy.on_insert(f"t{i}", m)

        evict = strategy.select_for_eviction(metas, 100)
        assert len(evict) >= 1

    def test_set_weights(self):
        strategy = HybridStrategy()
        strategy.set_weights(frequency=0.5, recency=0.3, priority=0.2)
        assert strategy._w_freq == 0.5


class TestCreateStrategy:
    def test_factory_lru(self):
        s = create_strategy("lru")
        assert s.name == "LRU"

    def test_factory_invalid(self):
        with pytest.raises(ValueError):
            create_strategy("invalid_strategy")


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:
    def test_repr(self, swapper_with_tensors):
        r = repr(swapper_with_tensors)
        assert "VRAMSwapper" in r

    def test_shutdown(self, swapper):
        swapper.shutdown()  # should not raise

    def test_get_stats(self, swapper):
        stats = swapper.get_stats()
        assert "strategy" in stats
        assert "total_swaps" in stats
