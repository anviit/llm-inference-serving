"""Fused Triton attention vs PyTorch SDPA (median via triton.testing.do_bench).
Run from the repo root: python benchmarks/bench_attention.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F, triton.testing as tt
from src.kernels.fused_attention import fused_attention
for H,D in ((32,64),(16,64)):
  for S in (128,256,512,1024,2048):
    q=torch.randn(1,H,S,D,dtype=torch.float16,device='cuda');k=torch.randn_like(q);v=torch.randn_like(q)
    ref=F.scaled_dot_product_attention(q,k,v,is_causal=True); out=fused_attention(q,k,v)
    err=(out-ref).abs().max().item()
    a=tt.do_bench(lambda:F.scaled_dot_product_attention(q,k,v,is_causal=True),warmup=100,rep=500,return_mode="median")
    b=tt.do_bench(lambda:fused_attention(q,k,v),warmup=100,rep=500,return_mode="median")
    print(f"H={H} D={D} S={S}: SDPA {a:.4f} ms  fused {b:.4f} ms  saved {a-b:+.4f} ms  speedup {a/b:.2f}x  maxerr {err:.4f}")
