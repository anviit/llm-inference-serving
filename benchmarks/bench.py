"""
benchmarks/bench.py

Async load test: TTFT, tokens/sec, P95 latency under concurrent requests.

Usage:
    python benchmarks/bench.py                                    # 100 concurrent, 500 requests
    python benchmarks/bench.py --concurrency 10 --requests 100   # lighter test
    python benchmarks/bench.py --no-cache                        # bypass Redis
"""

import argparse
import asyncio
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import httpx
import pynvml
from rich.console import Console
from rich.table import Table

console = Console()
GATEWAY_URL = "http://localhost:8080"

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


@dataclass
class Result:
    success: bool
    ttft_ms: float = 0
    total_ms: float = 0
    tokens_per_sec: float = 0
    n_tokens: int = 0
    cache_hit: bool = False
    wall_ms: float = 0
    error: Optional[str] = None


async def request(client, prompt, max_tokens, no_cache):
    t0 = time.perf_counter()
    try:
        r = await client.post(
            f"{GATEWAY_URL}/generate",
            json={"prompt": prompt, "max_new_tokens": max_tokens, "no_cache": no_cache},
            timeout=120.0,
        )
        wall_ms = (time.perf_counter() - t0) * 1000
        d = r.json()
        if r.status_code != 200:
            return Result(success=False, error=f"HTTP {r.status_code}", wall_ms=wall_ms)
        return Result(
            success=True,
            ttft_ms=d.get("ttft_ms", 0),
            total_ms=d.get("total_ms", 0),
            tokens_per_sec=d.get("tokens_per_sec", 0),
            n_tokens=d.get("n_tokens", 0),
            cache_hit=d.get("cache_status") == "HIT",
            wall_ms=wall_ms,
        )
    except Exception as e:
        return Result(success=False, error=str(e), wall_ms=(time.perf_counter()-t0)*1000)


async def load_test(concurrency, total, max_tokens, no_cache):
    sem = asyncio.Semaphore(concurrency)
    pynvml.nvmlInit()
    nvml = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_samples, mem_samples = [], []
    stop = asyncio.Event()

    async def gpu_sampler():
        while not stop.is_set():
            u = pynvml.nvmlDeviceGetUtilizationRates(nvml)
            m = pynvml.nvmlDeviceGetMemoryInfo(nvml)
            gpu_samples.append(u.gpu)
            mem_samples.append(m.used // (1024**2))
            await asyncio.sleep(0.5)

    async def bounded(client, prompt, i):
        async with sem:
            return await request(client, prompt, max_tokens, no_cache)

    limits = httpx.Limits(max_connections=concurrency+10, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        sampler = asyncio.create_task(gpu_sampler())
        console.print(f"[cyan]Sending {total} requests @ concurrency={concurrency}...[/]")
        t_start = time.perf_counter()
        results = await asyncio.gather(*[
            bounded(client, PROMPTS[i % len(PROMPTS)], i) for i in range(total)
        ])
        elapsed = time.perf_counter() - t_start
        stop.set()
        sampler.cancel()

    console.print(f"[green]✓ Done in {elapsed:.1f}s  ({total/elapsed:.1f} RPS)[/]")
    return results, gpu_samples, mem_samples


def report(results, gpu_s, mem_s, args):
    ok = [r for r in results if r.success]
    fail = [r for r in results if not r.success]

    def pct(vals, p):
        s = sorted(vals)
        return s[int(len(s)*p)]

    def stats(vals):
        s = sorted(vals)
        n = len(s)
        return dict(min=s[0], p50=s[n//2], p90=s[int(n*.9)],
                    p95=s[int(n*.95)], p99=s[int(n*.99)], max=s[-1],
                    mean=statistics.mean(s))

    ttft  = [r.ttft_ms for r in ok]
    total = [r.total_ms for r in ok]
    wall  = [r.wall_ms for r in ok]
    tps   = [r.tokens_per_sec for r in ok if r.tokens_per_sec > 0]
    hits  = sum(1 for r in ok if r.cache_hit)

    console.print("\n[bold cyan]═══ BENCHMARK RESULTS ═══════════════════════════════[/]")

    t = Table(title="Latency (ms)")
    t.add_column("Metric", style="bold")
    for c in ["MIN", "P50", "P90", "P95", "P99", "MAX", "MEAN"]:
        t.add_column(c, justify="right")
    for name, vals in [("TTFT", ttft), ("Server total", total), ("Wall-clock", wall)]:
        s = stats(vals)
        t.add_row(name, f"{s['min']:.0f}", f"{s['p50']:.0f}", f"{s['p90']:.0f}",
                  f"{s['p95']:.0f}", f"{s['p99']:.0f}", f"{s['max']:.0f}", f"{s['mean']:.0f}")
    console.print(t)

    t2 = Table(title="Throughput & Health")
    t2.add_column("Metric")
    t2.add_column("Value", justify="right")
    t2.add_row("Tokens/sec mean",    f"{statistics.mean(tps):.1f}")
    t2.add_row("Tokens/sec P50",     f"{pct(tps,.50):.1f}")
    t2.add_row("Success rate",       f"{len(ok)/len(results)*100:.1f}%")
    t2.add_row("Cache hit rate",     f"{hits/max(len(ok),1)*100:.1f}%")
    t2.add_row("Concurrency",        str(args.concurrency))
    t2.add_row("Total requests",     str(len(results)))
    t2.add_row("Failed",             str(len(fail)))
    console.print(t2)

    if gpu_s:
        t3 = Table(title="GPU (during test)")
        t3.add_column("Metric")
        t3.add_column("Value", justify="right")
        t3.add_row("GPU Util mean", f"{statistics.mean(gpu_s):.0f}%")
        t3.add_row("GPU Util max",  f"{max(gpu_s)}%")
        t3.add_row("Mem peak",      f"{max(mem_s)} MB")
        console.print(t3)

    if fail:
        errs = defaultdict(int)
        for r in fail:
            errs[r.error] += 1
        console.print("[red]Errors:[/]")
        for e, n in errs.items():
            console.print(f"  [{n}x] {e}")

    p95_wall = stats(wall)["p95"]
    console.print(f"\n[bold]P95 wall-clock: {p95_wall:.0f}ms[/]")


async def main(args):
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(f"{GATEWAY_URL}/health", timeout=5.0)
            data = r.json()
            console.print(f"[green]✓ Gateway healthy — Redis: {data.get('redis', 'N/A')}[/]")
        except Exception as e:
            console.print(f"[red]Gateway unreachable: {e}[/]")
            console.print("Start with: bash scripts/04_run_gateway.sh")
            return

    results, gpu_s, mem_s = await load_test(
        args.concurrency, args.requests, args.max_tokens, args.no_cache
    )
    report(results, gpu_s, mem_s, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=100)
    parser.add_argument("--requests",    type=int, default=500)
    parser.add_argument("--max-tokens",  type=int, default=100)
    parser.add_argument("--no-cache",    action="store_true")
    parser.add_argument("--url",         default=GATEWAY_URL)
    args = parser.parse_args()
    GATEWAY_URL = args.url
    asyncio.run(main(args))
