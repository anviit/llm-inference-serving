"""
profiling/gpu_monitor.py
Run in a separate terminal while benchmarking.

Usage:
    python profiling/gpu_monitor.py
    python profiling/gpu_monitor.py --interval 0.25 --output profiling/run1.csv
"""

import argparse, csv, signal, statistics, time
from datetime import datetime
import pynvml
from rich.console import Console
from rich.live import Live
from rich.table import Table

console = Console()
_running = True

def _stop(sig, frame):
    global _running
    _running = False

def sample(handle, n):
    util  = pynvml.nvmlDeviceGetUtilizationRates(handle)
    mem   = pynvml.nvmlDeviceGetMemoryInfo(handle)
    temp  = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
    plim  = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000
    sm    = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
    return dict(
        ts=datetime.now().strftime("%H:%M:%S"),
        gpu_util=util.gpu, mem_util=util.memory,
        mem_used_mb=mem.used//(1024**2), mem_total_mb=mem.total//(1024**2),
        mem_pct=int(mem.used/mem.total*100),
        sm_mhz=sm, temp_c=temp, power_w=power, plim_w=plim, n=n,
    )

def make_table(s):
    def bar(p, w=20): return "█"*(p*w//100) + "░"*(w - p*w//100)
    t = Table(title=f"RTX 4050L — {s['ts']}", expand=False)
    t.add_column("Metric", style="bold", min_width=16)
    t.add_column("Value", min_width=30)
    t.add_row("GPU Util",    f"{s['gpu_util']:3d}%  {bar(s['gpu_util'])}")
    t.add_row("Mem",         f"{s['mem_pct']:3d}%  {bar(s['mem_pct'])}  ({s['mem_used_mb']}/{s['mem_total_mb']} MB)")
    t.add_row("SM Clock",    f"{s['sm_mhz']} MHz")
    t.add_row("Temp",        f"{s['temp_c']}°C")
    t.add_row("Power",       f"{s['power_w']:.0f} / {s['plim_w']:.0f} W")
    t.add_row("Samples",     str(s["n"]))
    return t

def run(interval, output):
    signal.signal(signal.SIGINT, _stop)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    name = pynvml.nvmlDeviceGetName(handle)
    console.print(f"[green]Monitoring: {name}  →  {output}[/]  [dim](Ctrl+C to stop)[/]")

    fields = ["ts","gpu_util","mem_used_mb","sm_mhz","temp_c","power_w"]
    gpu_h, mem_h = [], []
    n = 0

    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        with Live(console=console, refresh_per_second=4) as live:
            while _running:
                s = sample(handle, n); n += 1
                gpu_h.append(s["gpu_util"]); mem_h.append(s["mem_used_mb"])
                live.update(make_table(s))
                w.writerow({k: s[k] for k in fields}); f.flush()
                time.sleep(interval)

    if n > 1:
        console.print(f"\nSummary ({n} samples):")
        console.print(f"  GPU util: mean={statistics.mean(gpu_h):.0f}%  max={max(gpu_h)}%")
        console.print(f"  Mem used: mean={statistics.mean(mem_h):.0f}MB  peak={max(mem_h)}MB")
    console.print(f"[green]✓ Saved {output}[/]")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--output", default="profiling/gpu_log.csv")
    args = p.parse_args()
    run(args.interval, args.output)
