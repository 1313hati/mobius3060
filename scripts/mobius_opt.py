"""Runtime optimisations for MOBIUS-1 Flash INT4 on a 12 GB RTX 3060.

- patch_int4_triton(): replace Int4.product with triton_int4_v2.int4_mm2.
- patch_sdpa_chunked(): split GQA text attention by KV-head group so PyTorch does not
  materialise expanded K/V for all query heads.
- patch_chunked_attention(): chunk the text branch of Attention.forward so q/k/v
  projections and the output buffer never hold the whole long text at once.
  Chunking tokens is mathematically identical (per-token projections and per-token norm,
  per-query softmax); it only changes how many rows are computed together.
"""
import torch
import torch.nn.functional as F


def patch_int4_triton(rows_threshold=2048):
    """Use the fused Triton INT4 matmul for small token batches (<= rows_threshold rows)
    and keep the stock dequant+cuBLAS path for bigger GEMMs, where cuBLAS is as fast or faster."""
    import sys
    from triton_int4_v2 import int4_mm2
    mods = [m for m in sys.modules if m.endswith("mobius_quant")]
    if not mods:
        raise RuntimeError("import the model first so mobius_quant is loaded")
    Int4 = sys.modules[mods[0]].Int4
    if getattr(Int4.product, "_mobius_triton", False):
        return
    orig = Int4.product

    def product(self, x, _=None):
        M = x.reshape(-1, x.shape[-1]).shape[0]
        if M <= rows_threshold:
            return int4_mm2(x, self.weight_packed, self.weight_scale, self.out, self.group,
                            block_n=128, block_k=64, num_warps=8)
        return orig(self, x, _)

    product._mobius_triton = True
    Int4.product = product


def patch_sdpa_chunked(budget_mb=256, min_seq=1024):
    if getattr(F, "_mobius_chunked", False):
        return F.scaled_dot_product_attention
    orig = F.scaled_dot_product_attention

    def chunked(query, key, value, *args, **kwargs):
        if query.ndim == 4 and query.shape[0] == 1:
            nq, nkv = query.shape[1], key.shape[1]
            if nq != nkv and nq % nkv == 0:
                g = nq // nkv
                outs = [orig(query[:, j * g:(j + 1) * g], key[:, j:j + 1], value[:, j:j + 1],
                             *args, **kwargs) for j in range(nkv)]
                return torch.cat(outs, dim=1)
            if (query.dtype == torch.float32 and query.shape[-2] == key.shape[-2]
                    and query.shape[-2] > min_seq):
                T, S = query.shape[-2], key.shape[-2]
                h = query.shape[1]
                rows = min(1024, max(1, int(budget_mb * 1024 * 1024 / max(1, h * S * 4))))
                if rows < T:
                    outs = [orig(query[..., i:i + rows, :], key, value, *args, **kwargs)
                            for i in range(0, T, rows)]
                    return torch.cat(outs, dim=-2)
        return orig(query, key, value, *args, **kwargs)

    chunked._mobius_chunked = True
    F.scaled_dot_product_attention = chunked
    return orig


def patch_chunked_attention(chunk=4096):
    """Chunk Attention.forward's text branch. Only used for a fresh read (note is None)
    with no extension adapter; otherwise the stock forward runs."""
    mods = [m for m in __import__("sys").modules if m.endswith("mobius_network")]
    if not mods:
        raise RuntimeError("import the model first so mobius_network is loaded")
    nm = __import__("sys").modules[mods[0]]
    if getattr(nm.Attention.forward, "_mobius_chunked_attn", False):
        return
    orig_forward = nm.Attention.forward
    attend = nm.attend
    rotate = nm.rotate

    def forward(self, x, run, turn, note, adapter):
        if adapter is not None or run.text <= chunk or note is not None:
            return orig_forward(self, x, run, turn, note, adapter)
        T = run.text
        head, pairs = self.head, self.pairs
        heads = self.q_proj.out // (2 * head)
        x_text = x[:T]
        Q = x.shape[0] - T
        if Q:
            xq = x[T:]
            qq, gate_q = self.q_proj(xq, adapter).view(Q, -1, 2 * head).chunk(2, -1)
            kq, vq = (t.view(Q, pairs, head) for t in (self.k_proj(xq, adapter), self.v_proj(xq, adapter)))
            turnq = (turn[0][T:T + Q], turn[1][T:T + Q])
            qq = rotate(self.q_norm(qq), turnq)
            kq = rotate(self.k_norm(kq), turnq)
        k_text = torch.empty((1, pairs, T, head), dtype=x.dtype, device=x.device)
        v_text = torch.empty_like(k_text)
        out = torch.empty((x.shape[0], x.shape[-1]), dtype=x.dtype, device=x.device)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            xc = x_text[s:e]
            turnc = (turn[0][s:e], turn[1][s:e])
            kc = rotate(self.k_norm(self.k_proj(xc, adapter).view(e - s, pairs, head)), turnc)
            vc = self.v_proj(xc, adapter).view(e - s, pairs, head)
            k_text[0, :, s:e, :] = kc.transpose(0, 1)
            v_text[0, :, s:e, :] = vc.transpose(0, 1)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            xc = x_text[s:e]
            turnc = (turn[0][s:e], turn[1][s:e])
            qc, gc = self.q_proj(xc, adapter).view(e - s, -1, 2 * head).chunk(2, -1)
            qc = rotate(self.q_norm(qc), turnc)
            at = F.scaled_dot_product_attention(qc.transpose(0, 1)[None], k_text, v_text,
                                                 enable_gqa=True)[0].transpose(0, 1)
            out[s:e] = self.o_proj((at * gc.sigmoid()).flatten(1), adapter)
        if Q:
            def side(t):
                table = t.new_zeros(run.count * run.longest, *t.shape[1:])
                return table.index_copy_(0, run.places, t).unflatten(0, (run.count, run.longest))
            got = attend(*(side(t).transpose(1, 2) for t in (qq, kq, vq)),
                         (k_text, v_text), run.real)
            got = run.behind_one_another(got.transpose(1, 2)).to(x.dtype)
            out[T:] = self.o_proj((got * gate_q.sigmoid()).flatten(1), adapter)
        return out, (k_text, v_text)

    forward._mobius_chunked_attn = True
    nm.Attention.forward = forward
