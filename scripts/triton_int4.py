"""Triton INT4 (group-32) dequant + BF16 matmul for MOBIUS-1 Flash INT4 projections."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _int4_mm_kernel(
    A, W, S, C,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_sn, stride_sk,
    stride_cm, stride_cn,
    GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + offs_k
        a = tl.load(A + offs_m[:, None] * stride_am + ks[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (ks[None, :] < K), other=0.0)
        w = tl.load(W + offs_n[:, None] * stride_wn + (ks[None, :] // 8) * stride_wk,
                    mask=(offs_n[:, None] < N) & (ks[None, :] < K), other=0)
        shift = (ks[None, :] & 7) * 4
        nib = (w >> shift) & 15
        s = tl.load(S + offs_n[:, None] * stride_sn + (ks[None, :] // GROUP) * stride_sk,
                    mask=(offs_n[:, None] < N) & (ks[None, :] < K), other=0.0)
        dq = ((nib.to(tl.float32) - 8.0) * s.to(tl.float32)).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(dq), out_dtype=tl.float32)
    c = acc.to(tl.bfloat16)
    tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def int4_mm(x, packed, scale, out, group, block_m=64, block_n=64, block_k=64, num_warps=4):
    orig = x.shape
    x2 = x.reshape(-1, orig[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M, K = x2.shape
    N = out
    C = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _int4_mm_kernel[grid](
        x2, packed, scale, C,
        M, N, K,
        x2.stride(0), x2.stride(1),
        packed.stride(0), packed.stride(1),
        scale.stride(0), scale.stride(1),
        C.stride(0), C.stride(1),
        GROUP=group, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return C.reshape(*orig[:-1], N)


def reference_int4(x, packed, scale, out, group):
    pairs = packed.view(torch.uint8)
    steps = torch.stack([pairs & 15, pairs >> 4], -1).view(out, -1, group)
    w = ((steps.float() - 8) * scale[..., None].float()).flatten(1).to(x.dtype)
    return F.linear(x, w)
