import asyncio, hashlib, json, os, time
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer
import pynvml

MODEL_ID=os.getenv("MODEL_ID","TinyLlama/TinyLlama-1.1B-Chat-v1.0")
REDIS_URL=os.getenv("REDIS_URL","redis://localhost:6379")
CACHE_TTL=3600; CACHE_PREFIX="llm:v1:"
_model=_tokenizer=_nvml_handle=_redis=None
_infer_lock=asyncio.Lock()

def _cache_key(p,n): return CACHE_PREFIX+hashlib.sha256(f"{p}|{n}".encode()).hexdigest()
async def _redis_get(k):
    try: v=await _redis.get(k); return json.loads(v) if v else None
    except: return None
async def _redis_set(k,v):
    try: await _redis.setex(k,CACHE_TTL,json.dumps(v))
    except: pass

def _infer_sync(prompt,max_new_tokens):
    inputs=_tokenizer(prompt,return_tensors="pt").to("cuda")
    n=inputs["input_ids"].shape[1]
    torch.cuda.synchronize(); t0=time.perf_counter()
    with torch.inference_mode(): _model(**inputs,use_cache=True)
    torch.cuda.synchronize(); ttft=(time.perf_counter()-t0)*1000
    torch.cuda.synchronize(); tg=time.perf_counter()
    with torch.inference_mode():
        out=_model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True,pad_token_id=_tokenizer.eos_token_id)
    torch.cuda.synchronize(); gen=(time.perf_counter()-tg)*1000
    ntok=out.shape[1]-n; text=_tokenizer.decode(out[0][n:],skip_special_tokens=True)
    return {"output":text,"ttft_ms":round(ttft,2),"total_ms":round(ttft+gen,2),
            "tokens_per_sec":round(ntok/(gen/1000),1) if gen>0 else 0,"n_tokens":ntok,
            "gpu_util":pynvml.nvmlDeviceGetUtilizationRates(_nvml_handle).gpu,
            "gpu_mem_mb":torch.cuda.memory_allocated()//(1024**2)}

@asynccontextmanager
async def lifespan(app):
    global _model,_tokenizer,_nvml_handle,_redis
    print(f"Loading {MODEL_ID}...")
    torch.set_float32_matmul_precision("high")
    _tokenizer=AutoTokenizer.from_pretrained(MODEL_ID)
    _model=AutoModelForCausalLM.from_pretrained(MODEL_ID,torch_dtype=torch.float16,device_map="cuda",low_cpu_mem_usage=True)
    _model.eval()
    d=torch.zeros(1,16,dtype=torch.long,device="cuda")
    for _ in range(3):
        with torch.inference_mode(): _model(d)
    torch.cuda.synchronize(); print("Model ready.")
    pynvml.nvmlInit(); _nvml_handle=pynvml.nvmlDeviceGetHandleByIndex(0)
    try:
        import redis.asyncio as r; _redis=r.from_url(REDIS_URL,decode_responses=True)
        await _redis.ping(); print(f"Redis connected")
    except Exception as e: print(f"Redis unavailable — no cache"); _redis=None
    print("✓ Gateway ready on :8080"); yield
    if _redis: await _redis.aclose()

app=FastAPI(title="LLM Inference Gateway",lifespan=lifespan)

@app.post("/generate")
async def generate(request: Request):
    b=await request.json(); prompt=b.get("prompt","").strip()
    max_new_tokens=int(b.get("max_new_tokens",100)); no_cache=bool(b.get("no_cache",False))
    if not prompt: return JSONResponse({"error":"prompt required"},status_code=400)
    if _redis and not no_cache:
        k=_cache_key(prompt,max_new_tokens); c=await _redis_get(k)
        if c: c["cache_status"]="HIT"; return JSONResponse(c,headers={"X-Cache":"HIT"})
    async with _infer_lock:
        result=await asyncio.to_thread(_infer_sync,prompt,max_new_tokens)
    result["cache_status"]="MISS"
    if _redis and not no_cache: asyncio.create_task(_redis_set(_cache_key(prompt,max_new_tokens),result))
    return JSONResponse(result,headers={"X-Cache":"MISS"})

@app.get("/health")
async def health():
    ok=False
    if _redis:
        try: ok=bool(await _redis.ping())
        except: pass
    return {"status":"ok","model":MODEL_ID,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none","redis":ok}

@app.get("/metrics")
async def metrics():
    u=pynvml.nvmlDeviceGetUtilizationRates(_nvml_handle); m=pynvml.nvmlDeviceGetMemoryInfo(_nvml_handle)
    r={"gpu_util_pct":u.gpu,"gpu_mem_used_mb":m.used//(1024**2),"gpu_mem_total_mb":m.total//(1024**2)}
    if _redis:
        try:
            i=await _redis.info("stats"); h=i.get("keyspace_hits",0); ms=i.get("keyspace_misses",0)
            r["cache_hit_rate"]=round(h/max(h+ms,1),3)
        except: pass
    return r
