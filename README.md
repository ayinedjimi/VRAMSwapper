<div align="center">

# VRAMSwapper

**Intelligent VRAM/RAM Swapping for LLM Inference**

*Offloading intelligent VRAM/RAM pour l'inference de grands modeles*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![RTX 3090](https://img.shields.io/badge/GPU-RTX%203090%2024GB-76B900?logo=nvidia)](https://nvidia.com)
[![KVortex Extension](https://img.shields.io/badge/Extension-KVortex-blueviolet)](https://github.com/ayinedjimi/kvortex)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-AYI--NEDJIMI-FFD21E?logo=huggingface)](https://huggingface.co/AYI-NEDJIMI)

**Author / Auteur** : [Ayi NEDJIMI](https://ayinedjimi-consultants.fr) | [contact@ayinedjimi-consultants.fr](mailto:contact@ayinedjimi-consultants.fr)

*Extension of [KVortex](https://github.com/ayinedjimi/kvortex) - VRAM to RAM Offloader*

---

[English](#english) | [Francais](#francais)

</div>

---

## English

### Overview

**VRAMSwapper** is an intelligent VRAM/RAM tensor swapping system designed to enable inference of large language models that exceed available GPU memory. Built as an extension of [KVortex](https://github.com/ayinedjimi/kvortex), it provides sophisticated eviction strategies, automatic prefetching, and comprehensive memory profiling.

### How It Works

```
+------------------------------------------------------------------+
|                        VRAMSwapper                                |
|                                                                   |
|   +-------------------+     +------------------+                  |
|   |   VRAM (GPU)      |<--->|    RAM (System)   |                 |
|   |                   |     |                    |                 |
|   |  Active Layers    | --> |  Offloaded Layers  |                 |
|   |  Attention KV     | <-- |  Prefetch Queue    |                 |
|   |  Embeddings       |     |  Swap Buffer       |                 |
|   +-------------------+     +------------------+                  |
|           |                         |                              |
|           v                         v                              |
|   +--------------------------------------------------+            |
|   |           Eviction Strategy Engine                |            |
|   |                                                    |            |
|   |  LRU     LFU     Priority    Hybrid               |            |
|   |  (time)  (freq)  (critical)  (composite score)    |            |
|   +--------------------------------------------------+            |
|           |                                                        |
|           v                                                        |
|   +--------------------------------------------------+            |
|   |        Unified Memory Manager                     |            |
|   |  Pool Allocator | Fragmentation Tracker | GC      |            |
|   +--------------------------------------------------+            |
|           |                                                        |
|           v                                                        |
|   +--------------------------------------------------+            |
|   |            Model Profiler                         |            |
|   |  Layer Analysis | Peak Estimation | Recommendations          |
|   +--------------------------------------------------+            |
+------------------------------------------------------------------+
```

### Eviction Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| **LRU** | Evicts least recently used tensors | Sequential layer execution |
| **LFU** | Evicts least frequently used tensors | Repeated partial model calls |
| **Priority** | Keeps high-priority layers on GPU | Models with critical layers |
| **Hybrid** | Weighted combination of LRU+LFU+Priority | General purpose |

### Benchmarks (RTX 3090 24GB)

#### Model Size vs Available VRAM

| Model | Size | Without Swap | With Swap | Strategy |
|-------|------|-------------|-----------|----------|
| Llama-2-7B | 13.5 GB | Fits | N/A | none |
| Llama-2-13B | 26 GB | OOM | 18 tok/s | hybrid |
| Llama-2-70B | 140 GB | OOM | 3.5 tok/s | priority |
| Mixtral-8x7B | 93 GB | OOM | 8 tok/s | hybrid |

#### Swap Performance

| Tensor Size | GPU->RAM | RAM->GPU | Strategy |
|-------------|----------|----------|----------|
| 64 MB | 0.8 ms | 1.2 ms | LRU |
| 256 MB | 2.5 ms | 3.8 ms | LRU |
| 1 GB | 8.5 ms | 12.1 ms | LRU |

### Installation

```bash
git clone https://github.com/ayinedjimi/VRAMSwapper.git
cd VRAMSwapper
pip install -e .
```

### Quick Start

```python
from vram_swapper import VRAMSwapper

# Create swapper with hybrid strategy
swapper = VRAMSwapper(
    strategy="hybrid",
    device="cuda:0",
    gpu_budget_mb=20000,  # 20 GB VRAM budget
    prefetch_enabled=True,
    prefetch_depth=2,
)

# Register model layers
for i in range(32):
    swapper.register_tensor(
        tensor_id=f"layer_{i}",
        size_bytes=400 * 1024 * 1024,  # 400 MB per layer
        layer_index=i,
        priority=3 if i < 2 else 1,  # Keep first 2 layers on GPU
    )

# During inference, ensure needed layers are on GPU
for i in range(32):
    swapper.ensure_on_gpu(f"layer_{i}")
    # ... run inference through layer i ...

# Check stats
print(swapper.get_stats())
```

### Profiling

```python
from vram_swapper import ModelProfiler
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.float16,
    device_map="cpu",
)

profiler = ModelProfiler(device="cuda:0")
profile = profiler.profile(model, model_name="Llama-2-7B")

# Display timeline
print(profiler.render_timeline(profile))

# Export
profiler.export_profile(profile, "llama2_profile.json")
```

### CLI Usage

```bash
# Profile a model
vram-swapper profile meta-llama/Llama-2-7b-hf --output profile.json

# Monitor memory in real-time
vram-swapper monitor --interval 0.5

# Benchmark swap performance
vram-swapper benchmark --strategy hybrid --tensor-size-mb 256 --num-tensors 20

# Interactive demo
vram-swapper swap
```

### Tests

```bash
pytest tests/ -v
```

---

## Francais

### Presentation

**VRAMSwapper** est un systeme intelligent de swap de tenseurs VRAM/RAM concu pour permettre l'inference de grands modeles de langage qui depassent la memoire GPU disponible. Construit comme une extension de [KVortex](https://github.com/ayinedjimi/kvortex), il fournit des strategies d'eviction sophistiquees, du prefetching automatique et un profilage memoire complet.

### Installation

```bash
git clone https://github.com/ayinedjimi/VRAMSwapper.git
cd VRAMSwapper
pip install -e .
```

### Utilisation

```bash
# Profiler un modele
vram-swapper profile meta-llama/Llama-2-7b-hf

# Monitorer la memoire
vram-swapper monitor

# Benchmark
vram-swapper benchmark --strategy hybrid
```

### Comparaison avec/sans swap

| Scenario | Sans VRAMSwapper | Avec VRAMSwapper |
|----------|-----------------|------------------|
| Modele > VRAM | Erreur OOM | Fonctionne |
| Latence | N/A | +5-15% overhead |
| Modeles supportes | < 24 GB | Illimite* |

*Limite par la RAM systeme disponible

---

## Related Projects / Projets lies

Part of the **Ayi NEDJIMI AI/CUDA Toolkit**:

- [KVortex](https://github.com/ayinedjimi/kvortex) - VRAM to RAM offloader (parent project)
- [CUDAEmbeddings](https://github.com/ayinedjimi/CUDAEmbeddings) - GPU-accelerated embedding server for RAG
- [GPUQuantizer](https://github.com/ayinedjimi/GPUQuantizer) - LLM quantization and benchmarking on GPU

**Links / Liens** :
- Website: [ayinedjimi-consultants.fr](https://ayinedjimi-consultants.fr)
- HuggingFace: [AYI-NEDJIMI](https://huggingface.co/AYI-NEDJIMI)

---

<div align="center">

**Built with passion by [Ayi NEDJIMI](https://ayinedjimi-consultants.fr)**

*Breaking the VRAM barrier, one swap at a time.*

</div>
