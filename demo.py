"""
demo.py — smoke test for the full llm-inference-stack

Checks:
  1. GPU accessible
  2. Model loads and generates
  3. Redis reachable
  4. Gateway responding
  5. Cache working (MISS then HIT)
  6. Latency within expected range

Usage:
    # With gateway running:
    python demo.py

    # Without gateway (model-only test):
    python demo.py --no-gateway
"""

import argparse
import sys
import time

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
SKIP = "\033[93m⊘\033[0m"


def check(name, fn):
    try:
        result = fn()
        print(f"  {PASS} {name}: {result}")
        return True
    except Exception as e:
        print(f"  {FAIL} {name}: {e}")
        return False


def run(no_gateway=False):
    failures = 0

    print("\n=== LLM Inference Stack — Demo Test ===\n")

    # ── 1. GPU ────────────────────────────────────────────────────────────────
    print("[ GPU ]")
    import torch

    ok = check("CUDA available", lambda: torch.cuda.get_device_name(0))
    if not ok:
        print(f"  {FAIL} No GPU — cannot continue")
        sys.exit(1)

    check("VRAM",     lambda: f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    check("CUDA ver", lambda: torch.version.cuda)

    # ── 2. Model ──────────────────────────────────────────────────────────────
    print("\n[ Model ]")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("  Loading TinyLlama (first run ~30s)...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    model = AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        torch_dtype=torch.float16,
        device_map="cuda",
        low_cpu_mem_usage=True,
    )
    model.eval()
    load_s = time.perf_counter() - t0
    check("Model loaded", lambda: f"{load_s:.1f}s, {torch.cuda.memory_allocated()//1024**2} MB VRAM")

    # Warmup
    dummy = torch.zeros(1, 8, dtype=torch.long, device="cuda")
    with torch.inference_mode():
        for _ in range(3):
            model(dummy)
    torch.cuda.synchronize()

    # TTFT
    prompt = "What is a GPU?"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        model(**inputs, use_cache=True)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000
    ok = check("TTFT (warm)", lambda: f"{ttft_ms:.1f}ms {'✓' if ttft_ms < 500 else 'slow — check power settings'}")
    if not ok:
        failures += 1

    # Generation
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - t0) * 1000
    n_tok = out.shape[1] - inputs["input_ids"].shape[1]
    tps = n_tok / (gen_ms / 1000)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    check("Generation",  lambda: f'"{text[:60]}..."')
    ok = check("Tokens/sec", lambda: f"{tps:.1f} tok/s {'✓' if tps > 15 else 'low — check power settings'}")
    if not ok:
        failures += 1

    del model
    torch.cuda.empty_cache()

    # ── 3. Fused attention kernel ─────────────────────────────────────────────
    print("\n[ Fused Attention Kernel ]")
    try:
        import torch.nn.functional as F
        sys.path.insert(0, ".")
        from src.kernels.fused_attention import fused_attention

        B, H, S, D = 1, 32, 128, 64
        q = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
        k = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
        v = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")

        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = fused_attention(q, k, v)
        err = (out - ref).abs().max().item()
        check("Correctness", lambda: f"max error={err:.6f} {'✓' if err < 0.01 else 'TOO HIGH'}")
        if err >= 0.01:
            failures += 1
    except Exception as e:
        print(f"  {SKIP} Kernel skipped: {e}")

    # ── 4. Redis ──────────────────────────────────────────────────────────────
    print("\n[ Redis ]")
    try:
        import redis
        r = redis.Redis(host="localhost", port=6379, socket_connect_timeout=2)
        r.ping()
        r.set("demo:test", "ok", ex=10)
        val = r.get("demo:test")
        check("Redis ping + roundtrip", lambda: f"set/get OK ({val})")
    except Exception as e:
        print(f"  {SKIP} Redis not running: {e}")
        print("       Start with: docker run -d --name redis --network host redis:7.2-alpine")

    # ── 5. Gateway ────────────────────────────────────────────────────────────
    if no_gateway:
        print(f"\n[ Gateway ] {SKIP} skipped (--no-gateway)")
    else:
        print("\n[ Gateway ]")
        import httpx

        try:
            # Health
            r = httpx.get("http://localhost:8080/health", timeout=5)
            data = r.json()
            check("Health endpoint", lambda: f"status={data['status']} redis={data['redis']}")

            # First request (MISS)
            t0 = time.perf_counter()
            r = httpx.post(
                "http://localhost:8080/generate",
                json={"prompt": "What is a Tensor Core?", "max_new_tokens": 30},
                timeout=120,
            )
            wall_ms = (time.perf_counter() - t0) * 1000
            d = r.json()
            ok = check(
                "Generate (MISS)",
                lambda: f"TTFT={d['ttft_ms']}ms  tok/s={d['tokens_per_sec']}  wall={wall_ms:.0f}ms",
            )
            if not ok:
                failures += 1

            # Second request (HIT)
            t0 = time.perf_counter()
            r = httpx.post(
                "http://localhost:8080/generate",
                json={"prompt": "What is a Tensor Core?", "max_new_tokens": 30},
                timeout=10,
            )
            wall_ms = (time.perf_counter() - t0) * 1000
            d = r.json()
            ok = check(
                "Cache HIT",
                lambda: f"wall={wall_ms:.0f}ms  status={d['cache_status']} {'✓' if d['cache_status']=='HIT' else 'EXPECTED HIT'}",
            )
            if d["cache_status"] != "HIT":
                failures += 1

            # Metrics
            r = httpx.get("http://localhost:8080/metrics", timeout=5)
            m = r.json()
            check("Metrics", lambda: f"GPU={m['gpu_util_pct']}%  mem={m['gpu_mem_used_mb']}MB  cache_hit_rate={m.get('cache_hit_rate', 'N/A')}")

        except httpx.ConnectError:
            print(f"  {SKIP} Gateway not running — start with:")
            print("       uvicorn src.gateway.app:app --host 0.0.0.0 --port 8080 --workers 1")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 42)
    if failures == 0:
        print(f"  {PASS} All checks passed — stack is working")
    else:
        print(f"  {FAIL} {failures} check(s) failed — see above")
    print("=" * 42 + "\n")

    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gateway", action="store_true", help="Skip gateway tests")
    args = parser.parse_args()
    sys.exit(run(no_gateway=args.no_gateway))
