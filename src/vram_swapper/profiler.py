"""
Model profiler for layer-by-layer VRAM analysis,
peak memory estimation, and offloading recommendations.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import gc
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch

logger = logging.getLogger(__name__)


@dataclass
class LayerProfile:
    """Profile data for a single model layer."""
    name: str
    index: int
    param_count: int
    param_size_mb: float
    activation_size_mb: float  # estimated
    dtype: str
    requires_grad: bool
    device: str
    priority: int = 0  # higher = keep on GPU
    tags: List[str] = field(default_factory=list)


@dataclass
class ModelProfile:
    """Complete profile of a model's memory requirements."""
    model_name: str
    total_params: int
    total_size_mb: float
    num_layers: int
    layers: List[LayerProfile]
    peak_vram_mb: float
    estimated_activation_mb: float
    recommended_gpu_layers: int
    recommended_strategy: str
    profiling_time_seconds: float
    gpu_name: str = ""
    gpu_total_mb: float = 0.0


class ModelProfiler:
    """
    Profile models for optimal VRAM/RAM placement.

    Analyzes a model layer-by-layer to determine:
    - Per-layer parameter size
    - Estimated activation memory
    - Peak VRAM requirement
    - Optimal number of layers to keep on GPU
    - Recommended eviction strategy

    Parameters
    ----------
    device : str
        GPU device for profiling.
    activation_multiplier : float
        Multiplier for estimating activation memory (relative to param size).
    """

    def __init__(
        self,
        device: str = "cuda:0",
        activation_multiplier: float = 2.0,
    ) -> None:
        self.device = device
        self._activation_mult = activation_multiplier
        self.gpu_available = torch.cuda.is_available()

    # ------------------------------------------------------------------
    # Profile a model
    # ------------------------------------------------------------------

    def profile(
        self,
        model: torch.nn.Module,
        model_name: str = "unknown",
        batch_size: int = 1,
        seq_length: int = 2048,
    ) -> ModelProfile:
        """
        Profile a PyTorch model's memory requirements.

        Parameters
        ----------
        model : torch.nn.Module
            The model to profile.
        model_name : str
            Human-readable name.
        batch_size : int
            Batch size for activation estimation.
        seq_length : int
            Sequence length for activation estimation.

        Returns
        -------
        ModelProfile
        """
        t0 = time.time()
        logger.info("Profiling model: %s", model_name)

        layers: List[LayerProfile] = []
        total_params = 0
        total_size = 0

        for idx, (name, module) in enumerate(model.named_modules()):
            params_in_module = sum(p.numel() for p in module.parameters(recurse=False))
            if params_in_module == 0:
                continue

            size_bytes = sum(
                p.numel() * p.element_size() for p in module.parameters(recurse=False)
            )
            size_mb = size_bytes / (1024 ** 2)

            # Estimate activation size
            activation_mb = size_mb * self._activation_mult / max(1, idx)

            # Determine device
            param_device = "cpu"
            for p in module.parameters(recurse=False):
                param_device = str(p.device)
                break

            # Determine dtype
            param_dtype = "unknown"
            for p in module.parameters(recurse=False):
                param_dtype = str(p.dtype)
                break

            # Auto-assign priority based on layer type
            priority = self._auto_priority(name, module)
            tags = self._auto_tags(name, module)

            layer = LayerProfile(
                name=name,
                index=idx,
                param_count=params_in_module,
                param_size_mb=round(size_mb, 3),
                activation_size_mb=round(activation_mb, 3),
                dtype=param_dtype,
                requires_grad=any(p.requires_grad for p in module.parameters(recurse=False)),
                device=param_device,
                priority=priority,
                tags=tags,
            )
            layers.append(layer)
            total_params += params_in_module
            total_size += size_bytes

        total_size_mb = total_size / (1024 ** 2)
        activation_total = sum(l.activation_size_mb for l in layers)
        peak_vram = total_size_mb + activation_total

        # GPU info
        gpu_name = ""
        gpu_total_mb = 0.0
        if self.gpu_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_total_mb = props.total_mem / (1024 ** 2)

        # Recommendations
        rec_layers = self._recommend_gpu_layers(layers, gpu_total_mb * 0.85)
        rec_strategy = self._recommend_strategy(layers, gpu_total_mb)

        elapsed = time.time() - t0

        profile = ModelProfile(
            model_name=model_name,
            total_params=total_params,
            total_size_mb=round(total_size_mb, 2),
            num_layers=len(layers),
            layers=layers,
            peak_vram_mb=round(peak_vram, 2),
            estimated_activation_mb=round(activation_total, 2),
            recommended_gpu_layers=rec_layers,
            recommended_strategy=rec_strategy,
            profiling_time_seconds=round(elapsed, 3),
            gpu_name=gpu_name,
            gpu_total_mb=round(gpu_total_mb, 1),
        )

        logger.info(
            "Profile complete: %d layers, %.0f MB total, peak=%.0f MB, "
            "recommend %d layers on GPU (%s strategy)",
            len(layers), total_size_mb, peak_vram, rec_layers, rec_strategy,
        )
        return profile

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------

    def _recommend_gpu_layers(
        self, layers: List[LayerProfile], vram_budget_mb: float
    ) -> int:
        """Determine how many layers fit on GPU within the VRAM budget."""
        if vram_budget_mb <= 0:
            return 0

        # Sort by priority descending (keep highest priority first)
        sorted_layers = sorted(layers, key=lambda l: l.priority, reverse=True)
        cumulative_mb = 0.0
        count = 0

        for layer in sorted_layers:
            needed = layer.param_size_mb + layer.activation_size_mb
            if cumulative_mb + needed <= vram_budget_mb:
                cumulative_mb += needed
                count += 1
            else:
                break

        return count

    @staticmethod
    def _recommend_strategy(
        layers: List[LayerProfile], gpu_total_mb: float
    ) -> str:
        """Recommend an eviction strategy based on model characteristics."""
        total_mb = sum(l.param_size_mb for l in layers)

        if total_mb <= gpu_total_mb * 0.7:
            return "none"  # Model fits comfortably
        elif total_mb <= gpu_total_mb * 1.5:
            return "lru"  # Moderate offloading needed
        elif total_mb <= gpu_total_mb * 3.0:
            return "hybrid"  # Significant offloading
        else:
            return "priority"  # Heavy offloading, need smart prioritization

    # ------------------------------------------------------------------
    # Auto-tagging
    # ------------------------------------------------------------------

    @staticmethod
    def _auto_priority(name: str, module: torch.nn.Module) -> int:
        """Assign priority based on layer type and name."""
        name_lower = name.lower()

        if "embed" in name_lower or "lm_head" in name_lower or "wte" in name_lower:
            return 3  # Embeddings are critical
        if "attn" in name_lower or "attention" in name_lower or "self_attn" in name_lower:
            return 2  # Attention layers
        if "mlp" in name_lower or "feed_forward" in name_lower or "ffn" in name_lower:
            return 1  # MLP / feed-forward
        if "norm" in name_lower or "layernorm" in name_lower or "rmsnorm" in name_lower:
            return 2  # Normalization (small but critical)
        return 0

    @staticmethod
    def _auto_tags(name: str, module: torch.nn.Module) -> List[str]:
        """Generate tags based on layer type."""
        tags = []
        name_lower = name.lower()

        if "embed" in name_lower:
            tags.append("embedding")
        if "attn" in name_lower or "attention" in name_lower:
            tags.append("attention")
        if "mlp" in name_lower or "ffn" in name_lower:
            tags.append("mlp")
        if "norm" in name_lower:
            tags.append("normalization")
        if "lm_head" in name_lower:
            tags.append("head")

        # Module type tags
        if isinstance(module, torch.nn.Linear):
            tags.append("linear")
        elif isinstance(module, torch.nn.Embedding):
            tags.append("embedding")
        elif isinstance(module, (torch.nn.LayerNorm,)):
            tags.append("layernorm")
        elif isinstance(module, torch.nn.Conv1d):
            tags.append("conv1d")

        return tags

    # ------------------------------------------------------------------
    # Timeline visualization (ASCII)
    # ------------------------------------------------------------------

    def render_timeline(self, profile: ModelProfile, width: int = 60) -> str:
        """
        Render an ASCII timeline showing VRAM usage across layers.

        Returns a multi-line string.
        """
        if not profile.layers:
            return "No layers to visualize."

        max_mb = max(l.param_size_mb + l.activation_size_mb for l in profile.layers)
        if max_mb <= 0:
            return "All layers have zero size."

        lines = [
            f"  Memory Timeline: {profile.model_name}",
            f"  GPU: {profile.gpu_name} ({profile.gpu_total_mb:.0f} MB)",
            f"  Total: {profile.total_size_mb:.0f} MB | Peak: {profile.peak_vram_mb:.0f} MB",
            f"  Recommended GPU layers: {profile.recommended_gpu_layers}/{profile.num_layers}",
            f"  Strategy: {profile.recommended_strategy}",
            "",
            f"  {'Layer':<30s} {'Size':>8s} {'Bar'}",
            "  " + "-" * (width + 45),
        ]

        for layer in profile.layers[:40]:  # limit display
            total = layer.param_size_mb + layer.activation_size_mb
            bar_len = int((total / max_mb) * width)
            bar = "#" * bar_len
            prio_marker = "*" * layer.priority

            short_name = layer.name[:28]
            lines.append(
                f"  {short_name:<30s} {total:>7.1f}M |{bar} {prio_marker}"
            )

        if len(profile.layers) > 40:
            lines.append(f"  ... and {len(profile.layers) - 40} more layers")

        lines.append("  " + "-" * (width + 45))
        lines.append(f"  Legend: # = memory, * = priority level")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_profile(self, profile: ModelProfile, output_path: str) -> None:
        """Export profile to a JSON file."""
        data = {
            "model_name": profile.model_name,
            "total_params": profile.total_params,
            "total_size_mb": profile.total_size_mb,
            "num_layers": profile.num_layers,
            "peak_vram_mb": profile.peak_vram_mb,
            "estimated_activation_mb": profile.estimated_activation_mb,
            "recommended_gpu_layers": profile.recommended_gpu_layers,
            "recommended_strategy": profile.recommended_strategy,
            "gpu_name": profile.gpu_name,
            "gpu_total_mb": profile.gpu_total_mb,
            "profiling_time_seconds": profile.profiling_time_seconds,
            "layers": [
                {
                    "name": l.name,
                    "index": l.index,
                    "param_count": l.param_count,
                    "param_size_mb": l.param_size_mb,
                    "activation_size_mb": l.activation_size_mb,
                    "dtype": l.dtype,
                    "priority": l.priority,
                    "tags": l.tags,
                }
                for l in profile.layers
            ],
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Profile exported to %s", output_path)
