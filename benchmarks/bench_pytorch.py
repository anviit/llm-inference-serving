"""
benchmarks/bench_pytorch.py

Benchmark PyTorch FP16 baseline — no Triton required.
Run first to establish latency floor.

Usage:
    python benchmarks/bench_pytorch.py
    python benchmarks/bench_pytorch.py --requests 50 --max-tokens 100
"""

import argparse
import statistics
import sys

import torch
import pynvml
from rich.console import Console
from rich.table import Table

sys.path.insert(0, ".")
from src.models.pytorch_baseline import PyTorchBaseline

console = Console()

PROMPTS = [
    "Explain the difference between L1 and L2 cache:",
    "What is the memory bandwidth of an RTX 4050?",
    "How does flash attention reduce memory usage?",
    "Describe the CUDA memory hierarchy:",
    "What are Tensor Cores and how do they work?",
    "Explain warp divergence and why it hurts performance:",
    "How does CUDA graph capture reduce overhead?",
    "What is the roofline model for GPU analysis?",
    "Explain pipelining in GPU architectures:",
    "What is shared memory vs global memory in CUDA?",
]


def run(model, n, max_tokens):
    results = []
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    for i in range(n):
        r = model.generate(PROMPTS[i % len(PROMPTS)], max_new_tokens=max_tokens)
        r["gpu_util_live"] = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        results.append(r)
        if (i + 1) % 10 == 0:
            console.print(f"  [{i+1}/{n}] TTFT={r['ttft_ms']:.1f}ms  tok/s={r['tokens_per_sec']:.1f}  GPU={r['gpu_util_live']}%")

    return results


def report(results):
    def pct(vals, p):
        s = sorted(vals)
        return s[int(len(s) * p)]

    ttft  = [r["ttft_ms"] for r in results]
    total = [r["total_ms"] for r in results]
    tps   = [r["tokens_per_sec"] for r in results]
    gpu   = [r["gpu_util_live"] for r in results]

    console.print("\n[bold cyan]═══ PyTorch FP16 Baseline ════════════════════════════[/]")

    t = Table(title="Latency (ms)")
    t.add_column("Metric", style="bold")
    for c in ["MIN", "P50", "P90", "P95", "P99", "MAX", "MEAN"]:
        t.add_column(c, justify="right")

    for name, vals in [("TTFT", ttft), ("Total", total)]:
        t.add_row(name,
            f"{min(vals):.1f}", f"{pct(vals,.50):.1f}", f"{pct(vals,.90):.1f}",
            f"{pct(vals,.95):.1f}", f"{pct(vals,.99):.1f}", f"{max(vals):.1f}",
            f"{statistics.mean(vals):.1f}")
    console.print(t)

    console.print(f"Tokens/sec : mean={statistics.mean(tps):.1f}  p50={pct(tps,.50):.1f}  min={min(tps):.1f}")
    console.print(f"GPU util   : mean={statistics.mean(gpu):.0f}%  max={max(gpu)}%")
    console.print(f"GPU mem    : {results[-1]['gpu_mem_mb']} MB")
    console.print("\n[dim]Record P50 TTFT and tok/s — these are your baseline numbers.[/]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests",   type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=100)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    console.print("[yellow]Loading TinyLlama...[/]")
    model = PyTorchBaseline()

    console.print(f"[cyan]Running {args.requests} requests @ max_tokens={args.max_tokens}[/]")
    results = run(model, args.requests, args.max_tokens)
    report(results)
