# RUNBOOK — LLM Inference Stack

**Tested on:** RTX 4050 Laptop GPU, CUDA 13, Python 3.12, WSL2, Ubuntu 22.04

---

## Prerequisites

```bash
# Verify before starting
nvidia-smi                        # must show your GPU
docker --version                  # 24+
docker run --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi  # GPU in Docker
python --version                  # 3.10+
free -h                           # need 11GB+ available RAM
```

**WSL2 memory** — must be set to 12GB. In `C:\Users\<you>\.wslconfig`:
```ini
[wsl2]
memory=12GB
swap=8GB
```
Then `wsl --shutdown` from PowerShell and reopen Ubuntu.

---

## Install

```bash
git clone <your-repo> llm-inference-stack
cd llm-inference-stack
bash scripts/install.sh
```

This auto-detects CUDA version and installs the right PyTorch build.

---

## Step 1 — Verify GPU

```bash
python src/models/pytorch_baseline.py
```

Run 1 will be slow (cuDNN warmup). Run 2/3 are your real numbers.

**Expected (RTX 4050L):**
```
--- Run 2 ---
TTFT:         25-85 ms
Tokens/sec:   30-45
GPU Mem:      2226 MB
GPU Util:     40-70%
```

---

## Step 2 — Baseline Benchmark

```bash
python benchmarks/bench_pytorch.py --requests 30 --max-tokens 100
```

**Record your P50 TTFT and tok/s** — this is your baseline to beat.

**Achieved on RTX 4050L:** P50 TTFT=22ms, tok/s mean=42.5

---

## Step 3 — Fused Attention Kernel

```bash
python src/kernels/fused_attention.py
```

Expected:
```
Max error vs PyTorch: 0.00xxxx
✓ Kernel correctness validated
Fused kernel:  1.2xx ms
PyTorch SDPA:  2.1xx ms
Speedup:       1.7x
```

---

## Step 4 — Triton Setup

```bash
bash scripts/03_setup_triton.sh
```

Expected:
```
✓ model.py present
✓ config.pbtxt present
```

---

## Step 5 — Launch Triton + Redis

```bash
docker compose -f docker/docker-compose.yml up -d
```

**Important:** Triton Python backend needs to load TinyLlama (2.2GB) — wait 2-3 minutes.

```bash
# Watch logs — wait for "Started GRPCInferenceService"
docker logs -f triton

# Verify model loaded
curl http://localhost:8000/v2/health/live
# → {"live":true}

curl http://localhost:8000/v2/models/tinyllama
# → {"name":"tinyllama",...,"state":"READY"}

# Verify Redis
redis-cli ping
# → PONG
```

**If Triton fails to start:**
```bash
docker logs triton 2>&1 | tail -30
# Common fix: transformers not installed in container
# The docker-compose.yml installs it on startup — check logs for pip errors
```

---

## Step 6 — Start FastAPI Gateway

Open a new terminal:
```bash
cd ~/llm-inference-stack
source .venv/bin/activate   # if using venv
bash scripts/04_run_gateway.sh
```

Verify:
```bash
curl http://localhost:8080/health
# → {"status":"ok","triton":true,"redis":true}
```

Test a real request:
```bash
curl -X POST http://localhost:8080/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "What is a GPU?", "max_new_tokens": 50}' \
    | python -m json.tool
```

Expected:
```json
{
    "output": "A GPU (Graphics Processing Unit) is...",
    "ttft_ms": 28.4,
    "tokens_per_sec": 41.2,
    "total_ms": 601.3,
    "n_tokens": 50,
    "cache_status": "MISS"
}
```

Run the same request again — should return instantly as cache HIT:
```bash
# Should return in <2ms
curl -X POST http://localhost:8080/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "What is a GPU?", "max_new_tokens": 50}'
```

---

## Step 7 — GPU Monitor (optional, run in separate terminal)

```bash
python profiling/gpu_monitor.py --output profiling/gpu_log.csv
```

---

## Step 8 — Full Load Test

```bash
# No cache — raw inference latency
python benchmarks/bench.py --concurrency 100 --requests 500 --no-cache

# With cache — realistic production load
python benchmarks/bench.py --concurrency 100 --requests 500
```

**Expected results (RTX 4050L, 100 concurrent):**
```
Latency (ms)
┌─────────────┬─────┬─────┬─────┬─────┬──────┐
│ Metric      │ P50 │ P90 │ P95 │ P99 │ MEAN │
├─────────────┼─────┼─────┼─────┼─────┼──────┤
│ TTFT        │  25 │  45 │  60 │  90 │   30 │
│ Wall-clock  │ 620 │ 750 │ 790 │ 900 │  640 │
└─────────────┴─────┴─────┴─────┴─────┴──────┘
Tokens/sec mean: 40-45
Cache hit rate: 60-80% (prompts repeat across 500 requests)
```

---

## Step 9 — Profiling

```bash
# CUDA event profiling
python profiling/profiler.py

# Torch profiler (view in TensorBoard)
tensorboard --logdir profiling/traces

# Nsight Systems (if installed)
nsys profile --trace=cuda,nvtx python benchmarks/bench_pytorch.py --requests 10
```

---

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/generate` | POST | Inference + cache |
| `/health` | GET | Triton + Redis health |
| `/metrics` | GET | GPU util, cache hit rate |
| `/cache/flush` | GET | Clear Redis cache |

---

## Tear Down

```bash
docker compose -f docker/docker-compose.yml down
pkill -f "uvicorn src.gateway"
redis-cli FLUSHALL
```

---

## Troubleshooting

**`Killed` during any script:**
→ OOM. Check `free -h`. Need 11GB+ available. Increase WSL2 memory.

**Triton model state not READY:**
→ `docker logs triton | tail -50` — usually transformers install failing.
→ Fix: add `transformers accelerate` to the docker-compose pip install line.

**Gateway 500 on /generate:**
→ Check `curl http://localhost:8000/v2/models/tinyllama` — model must be READY.

**Low tok/s:**
→ Check `nvidia-smi` — GPU should be at max clock (~2000MHz for 4050L).
→ On battery: plug in. Windows power plan: set to High Performance.

**`ModuleNotFoundError: src`:**
```bash
pip install -e .
# or
export PYTHONPATH=$(pwd)
```
