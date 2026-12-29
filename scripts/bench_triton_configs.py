#!/usr/bin/env python3
"""Benchmark Triton INT4 kernel configs on the main gate_proj shape (1024x12288x4096)."""
import sys, time, torch
sys.path.insert(0, "/home/hati/code/llmlab/research-log/mobius-1-flash/scripts")
from triton_int4 import int4_mm, reference_int4
from triton_int4_v2 import int4_mm2

torch.manual_seed(0)
G = 32
M, N, K = 1024, 12288, 4096
packed = torch.randint(0, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
scale = (torch.rand(N, K // G, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
ref = reference_int4(x, packed, scale, N, G)
configs = [
    ("v1 64x64x64 w4", lambda: int4_mm(x, packed, scale, N, G, 64, 64, 64, 4)),
    ("v2 64x64x64 w4", lambda: int4_mm2(x, packed, scale, N, G, 64, 64, 64, 4)),
    ("v2 32x128x64 w4", lambda: int4_mm2(x, packed, scale, N, G, 32, 128, 64, 4)),
    ("v2 64x128x64 w4", lambda: int4_mm2(x, packed, scale, N, G, 64, 128, 64, 4)),
    ("v2 64x128x64 w8", lambda: int4_mm2(x, packed, scale, N, G, 64, 128, 64, 8)),
    ("v2 128x128x64 w8", lambda: int4_mm2(x, packed, scale, N, G, 128, 128, 64, 8)),
    ("v2 64x64x128 w4", lambda: int4_mm2(x, packed, scale, N, G, 64, 64, 128, 4)),
    ("v2 32x64x128 w4", lambda: int4_mm2(x, packed, scale, N, G, 32, 64, 128, 4)),
]
for name, fn in configs:
    try:
        out = fn(); torch.cuda.synchronize()
        diff = (out.float() - ref.float()).abs().max().item()
        for _ in range(3): fn()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10): fn()
        torch.cuda.synchronize(); dt = (time.time() - t0) / 10
        tflops = 2 * M * N * K / dt / 1e12
        print(f"{name:22s} {dt*1000:7.2f} ms  {tflops:5.1f} TFLOPS  maxdiff {diff:.4f}", flush=True)
    except Exception as e:
        print(name, "ERR", repr(e)[:200], flush=True)
for _ in range(2): reference_int4(x, packed, scale, N, G)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(10): reference_int4(x, packed, scale, N, G)
torch.cuda.synchronize(); dt = (time.time() - t0) / 10
print(f"{'reference':22s} {dt*1000:7.2f} ms  {2*M*N*K/dt/1e12:5.1f} TFLOPS", flush=True)
