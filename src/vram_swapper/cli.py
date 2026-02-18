"""
Command-line interface for VRAMSwapper.

Sub-commands: swap, profile, monitor, benchmark

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ------------------------------------------------------------------
# Sub-commands
# ------------------------------------------------------------------

def cmd_profile(args: argparse.Namespace) -> None:
    """Profile a model for VRAM/RAM placement."""
    import torch
    from transformers import AutoModelForCausalLM

    from vram_swapper.profiler import ModelProfiler

    print(f"\nLoading model {args.model} for profiling ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=args.trust_remote_code,
    )

    profiler = ModelProfiler(device=args.device)
    profile = profiler.profile(model, model_name=args.model)

    # Display
    print("\n" + "=" * 70)
    print("  VRAMSwapper - Model Profile")
    print("=" * 70)
    print(f"  Model           : {profile.model_name}")
    print(f"  Parameters      : {profile.total_params:,}")
    print(f"  Total size      : {profile.total_size_mb:.0f} MB")
    print(f"  Layers          : {profile.num_layers}")
    print(f"  Peak VRAM       : {profile.peak_vram_mb:.0f} MB")
    print(f"  Activations     : {profile.estimated_activation_mb:.0f} MB")
    print(f"  GPU recommended : {profile.recommended_gpu_layers} layers")
    print(f"  Strategy        : {profile.recommended_strategy}")
    print("=" * 70)

    # Timeline
    timeline = profiler.render_timeline(profile)
    print("\n" + timeline)

    # Export
    if args.output:
        profiler.export_profile(profile, args.output)
        print(f"\n  Profile exported to {args.output}")

    del model


def cmd_monitor(args: argparse.Namespace) -> None:
    """Monitor GPU and RAM in real-time."""
    import torch
    from vram_swapper.memory_manager import UnifiedMemoryManager

    mm = UnifiedMemoryManager(device=args.device)

    print("\n  VRAMSwapper - Memory Monitor")
    print("  Press Ctrl+C to stop\n")

    try:
        while True:
            snap = mm.snapshot()
            print(
                f"\r  GPU: {snap.gpu_used_mb:>8.0f}/{snap.gpu_total_mb:.0f} MB "
                f"| RAM: {snap.ram_used_mb:>8.0f}/{snap.ram_total_mb:.0f} MB "
                f"| Avail: {snap.ram_available_mb:.0f} MB "
                f"| Frag: {snap.fragmentation_ratio:.3f}",
                end="",
                flush=True,
            )
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n\n  Monitoring stopped.")
    finally:
        mm.shutdown()


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Benchmark swap performance."""
    import torch
    from vram_swapper.swapper import VRAMSwapper
    from vram_swapper.memory_manager import UnifiedMemoryManager

    print("\n  VRAMSwapper - Swap Benchmark")
    print(f"  Strategy     : {args.strategy}")
    print(f"  Tensor size  : {args.tensor_size_mb} MB")
    print(f"  Num tensors  : {args.num_tensors}")
    print(f"  Iterations   : {args.iterations}\n")

    swapper = VRAMSwapper(
        strategy=args.strategy,
        device=args.device,
        gpu_budget_mb=args.gpu_budget,
        prefetch_enabled=False,
    )

    tensor_size_bytes = int(args.tensor_size_mb * 1024 * 1024)
    shape = (tensor_size_bytes // 2,)  # float16

    # Allocate tensors
    for i in range(args.num_tensors):
        tid = f"tensor_{i:04d}"
        swapper.register_tensor(tid, tensor_size_bytes, layer_index=i, priority=i % 4)
        swapper._mm.allocate_gpu(tid, shape, dtype=torch.float16)

    # Benchmark swaps
    swap_times: list = []
    for iteration in range(args.iterations):
        for i in range(args.num_tensors):
            tid = f"tensor_{i:04d}"
            t0 = time.perf_counter()
            swapper.offload_to_ram(tid, reason="benchmark")
            elapsed = (time.perf_counter() - t0) * 1000
            swap_times.append(elapsed)

            t0 = time.perf_counter()
            swapper.ensure_on_gpu(tid)
            elapsed = (time.perf_counter() - t0) * 1000
            swap_times.append(elapsed)

    # Results
    import statistics
    avg = statistics.mean(swap_times)
    p50 = sorted(swap_times)[len(swap_times) // 2]
    p95 = sorted(swap_times)[int(len(swap_times) * 0.95)]

    stats = swapper.get_stats()

    print("=" * 60)
    print("  Benchmark Results")
    print("=" * 60)
    print(f"  Total swaps     : {stats['total_swaps']}")
    print(f"  Avg swap time   : {avg:.2f} ms")
    print(f"  P50 latency     : {p50:.2f} ms")
    print(f"  P95 latency     : {p95:.2f} ms")
    print(f"  Transferred     : {stats['total_transferred_gb']:.3f} GB")
    print(f"  Peak GPU        : {stats['peak_gpu_mb']:.0f} MB")
    print(f"  Peak RAM        : {stats['peak_ram_mb']:.0f} MB")
    print("=" * 60)

    swapper.shutdown()


def cmd_swap(args: argparse.Namespace) -> None:
    """Interactive swap demonstration."""
    print("\n  VRAMSwapper - Interactive Demo")
    print("  Use the Python API for production workloads.")
    print("\n  Example:")
    print("    from vram_swapper import VRAMSwapper")
    print('    swapper = VRAMSwapper(strategy="hybrid")')
    print('    swapper.register_tensor("layer_0", size_bytes=1024*1024*100)')
    print('    swapper.ensure_on_gpu("layer_0")')
    print('    swapper.offload_to_ram("layer_0")')
    print()


# ------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram-swapper",
        description="VRAMSwapper - Intelligent VRAM/RAM Swapping",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")

    # profile
    p_prof = sub.add_parser("profile", help="Profile a model")
    p_prof.add_argument("model", help="Model name or path")
    p_prof.add_argument("--device", default="cuda:0")
    p_prof.add_argument("--output", default=None, help="Export JSON path")
    p_prof.add_argument("--trust-remote-code", action="store_true")

    # monitor
    p_mon = sub.add_parser("monitor", help="Real-time memory monitor")
    p_mon.add_argument("--device", default="cuda:0")
    p_mon.add_argument("--interval", type=float, default=1.0)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Benchmark swap performance")
    p_bench.add_argument("--strategy", default="lru", choices=["lru", "lfu", "priority", "hybrid"])
    p_bench.add_argument("--device", default="cuda:0")
    p_bench.add_argument("--tensor-size-mb", type=float, default=64.0)
    p_bench.add_argument("--num-tensors", type=int, default=10)
    p_bench.add_argument("--iterations", type=int, default=5)
    p_bench.add_argument("--gpu-budget", type=float, default=4096.0)

    # swap (demo)
    sub.add_parser("swap", help="Interactive swap demonstration")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _setup_logging(getattr(args, "verbose", False))

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    cmds = {
        "profile": cmd_profile,
        "monitor": cmd_monitor,
        "benchmark": cmd_benchmark,
        "swap": cmd_swap,
    }
    cmds[args.command](args)


if __name__ == "__main__":
    main()
