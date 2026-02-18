"""
VRAMSwapper - Intelligent VRAM/RAM Swapping for LLM Inference
==============================================================

Extension of KVortex providing intelligent VRAM<->RAM offloading
with multiple eviction strategies for running large models on
limited GPU memory.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Ayi NEDJIMI"
__email__ = "contact@ayinedjimi-consultants.fr"
__url__ = "https://github.com/ayinedjimi/VRAMSwapper"

from vram_swapper.swapper import VRAMSwapper
from vram_swapper.memory_manager import UnifiedMemoryManager
from vram_swapper.profiler import ModelProfiler
from vram_swapper.strategies import (
    LRUStrategy,
    LFUStrategy,
    PriorityStrategy,
    HybridStrategy,
)

__all__ = [
    "VRAMSwapper",
    "UnifiedMemoryManager",
    "ModelProfiler",
    "LRUStrategy",
    "LFUStrategy",
    "PriorityStrategy",
    "HybridStrategy",
]
