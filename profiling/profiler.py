"""
profiling/profiler.py

CUDA event timing + NVTX markers for kernel-level profiling.

Usage:
    python profiling/profiler.py                  # compare fused vs PyTorch attention
    nsys profile python profiling/profiler.py     # full Nsight Systems trace
"""

import contextlib
import time
import torch
import pynvml

try:
    import nvtx
    _HAS_NVTX = True
except ImportError:
    _HAS_NVTX = False


class CUDATimer:
    """
    Microsecond GPU timing via CUDA events.
    CPU timers measure dispatch time not execution — can be 2-5ms off.
    CUDA events record on the GPU stream: measures actual execution.
    """
    def __enter__(self):
        self._s = torch.cuda.Event(enable_timing=True)
        self._e = torch.cuda.Event(enable_timing=True)
        self._s.record()
        self._cpu_t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self._e.record()
        torch.cuda.synchronize()
        self.cuda_ms = self._s.elapsed_time(self._e)
        self.cpu_ms  = (time.perf_counter() - self._cpu_t0) * 1000


class Profiler:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.results = []
        pynvml.nvmlInit()
        self._nvml = pynvml.nvmlDeviceGetHandleByIndex(0)

    @contextlib.contextmanager
    def region(self, name):
        if not self.enabled:
            yield; return

        mem_before = torch.cuda.memory_allocated()
        if _HAS_NVTX:
            nvtx.push(name)

        with CUDATimer() as t:
            yield

        if _HAS_NVTX:
            nvtx.pop()

        self.results.append(dict(
            name=name,
            cuda_ms=t.cuda_ms,
            cpu_ms=t.cpu_ms,
            mem_delta_mb=(torch.cuda.memory_allocated() - mem_before) / 1e6,
        ))

    def report(self):
        print(f"\n{'Region':<28} {'CUDA ms':>9} {'CPU ms':>9} {'Async gap':>10} {'ΔMem MB':>9}")
        print("-" * 70)
        for r in self.results:
            print(f"{r['name']:<28} {r['cuda_ms']:>9.3f} {r['cpu_ms']:>9.3f} "
                  f"{r['cpu_ms']-r['cuda_ms']:>10.3f} {r['mem_delta_mb']:>9.1f}")

    def gpu_state(self):
        util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml)
        mem  = pynvml.nvmlDeviceGetMemoryInfo(self._nvml)
        return dict(
            gpu_util=util.gpu,
            mem_used_mb=mem.used//(1024**2),
            mem_free_mb=mem.free//(1024**2),
        )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.kernels.fused_attention import fused_attention

    profiler = Profiler()
    B, H, S, D = 1, 32, 512, 64
    q = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
    k = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
    v = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")

    # Warmup
    for _ in range(5):
        fused_attention(q, k, v)
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()

    for _ in range(20):
        with profiler.region("fused_attention"):
            fused_attention(q, k, v)
        with profiler.region("pytorch_sdpa"):
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    profiler.report()
    print("\nGPU:", profiler.gpu_state())
