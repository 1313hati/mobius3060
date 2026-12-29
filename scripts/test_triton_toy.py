#!/usr/bin/env python3
"""Unit test + speed comparison for the Triton INT4 matmul (toy linear)."""
import sys, time, torch
sys.path.insert(0, "/home/hati/code/llmlab/research-log/mobius-1-flash/scripts")
from triton_int4 import int4_mm, reference_int4

torch.manual_seed(0)
G = 32
for (M, N, K) in [(1, 128, 256), (64, 256, 512), (1024, 12288, 4096)]:
    packed = torch.randint(0, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
    scale = (torch.rand(N, K // G, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ref = reference_int4(x, packed, scale, N, G)
    out = int4_mm(x, packed, scale, N, G)
    diff = (out.float() - ref.float()).abs()
    print("shape", M, N, K, "maxdiff", round(diff.max().item(), 5), "mean", round(diff.mean().item(), 6),
          "ref scale", round(ref.float().abs().mean().item(), 4), flush=True)
    for _ in range(3):
        int4_mm(x, packed, scale, N, G)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        int4_mm(x, packed, scale, N, G)
    torch.cuda.synchronize(); tr = (time.time() - t0) / 10
    for _ in range(3):
        reference_int4(x, packed, scale, N, G)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        reference_int4(x, packed, scale, N, G)
    torch.cuda.synchronize(); rf = (time.time() - t0) / 10
    print("  triton %.4fs  ref %.4fs  speedup %.2fx" % (tr, rf, rf / tr), flush=True)
