"""Triton INT4 matmul v2: unpack once per word block (no 8x duplicate word loads)."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _int4_mm_kernel2(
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
    SW: tl.constexpr = BLOCK_K // 8
    SG: tl.constexpr = BLOCK_K // GROUP
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A + offs_m[:, None] * stride_am + ks[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (ks[None, :] < K), other=0.0)
        kw = k0 // 8 + tl.arange(0, SW)
        w = tl.load(W + offs_n[:, None] * stride_wn + kw[None, :] * stride_wk,
                    mask=(offs_n[:, None] < N) & (kw[None, :] < (K // 8)), other=0)
        shifts = tl.arange(0, 8) * 4
        nib = tl.reshape((w[:, :, None] >> shifts[None, None, :]) & 15, (BLOCK_N, BLOCK_K))
        nib = tl.where(ks[None, :] < K, nib, 8)
        sg = k0 // GROUP + tl.arange(0, SG)
        s = tl.load(S + offs_n[:, None] * stride_sn + sg[None, :] * stride_sk,
                    mask=(offs_n[:, None] < N) & (sg[None, :] < (K // GROUP)), other=0.0)
        s3 = tl.reshape(tl.broadcast_to(s[:, :, None], (BLOCK_N, SG, GROUP)), (BLOCK_N, BLOCK_K))
        dq = ((nib.to(tl.float32) - 8.0) * s3.to(tl.float32)).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(dq), out_dtype=tl.float32)
    c = acc.to(tl.bfloat16)
    tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def int4_mm2(x, packed, scale, out, group, block_m=None, block_n=128, block_k=64, num_warps=8, num_stages=3):
    orig = x.shape
    x2 = x.reshape(-1, orig[-1])
    M, K = x2.shape
    if block_m is None:
        block_m = min(128, max(16, 1 << (max(1, M) - 1).bit_length()))
    N = out
    C = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _int4_mm_kernel2[grid](
        x2, packed, scale, C,
        M, N, K,
        x2.stride(0), x2.stride(1),
        packed.stride(0), packed.stride(1),
        scale.stride(0), scale.stride(1),
        C.stride(0), C.stride(1),
        GROUP=group, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=num_stages,
    )
    return C.reshape(*orig[:-1], N)
