#!/usr/bin/env python3
"""MOBIUS-1 Flash INT4 fast loader and demo for one 12 GB RTX 3060.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/mobius_fast.py \
        /path/to/mobius-1-flash-int4-textonly

Loads the official vllm-sr/mobius-1-flash-INT4 checkpoint, applies:
  * adaptive fused Triton INT4 matmul (rows <= 2048; stock cuBLAS above),
  * GQA-head-grouped SDPA,
  * chunked text attention (4,096 tokens) for long reads.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_mobius(model_dir: str, extensions=False, triton: bool = True, rows_threshold: int = 2048,
                chunked_attention: bool = True, chunk: int = 4096):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, device_map="cuda",
                                      extensions=extensions)
    if triton:
        from mobius_opt import patch_int4_triton
        patch_int4_triton(rows_threshold=rows_threshold)
    if chunked_attention:
        from mobius_opt import patch_sdpa_chunked, patch_chunked_attention
        patch_sdpa_chunked()
        patch_chunked_attention(chunk=chunk)
    return model


if __name__ == "__main__":
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "mobius-1-flash-int4-textonly"
    exts = ["verify", "extract", "span", "relation"] if "--text-ext" in sys.argv else False
    model = load_mobius(model_dir, extensions=exts)
    out = model.decide(
        "My order came broken. I want my money back today.",
        {"team": {"type": "choice", "instructions": "Which team should answer?",
                  "criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}},
         "upset": {"type": "noul", "instructions": "Is the customer upset?"}})
    print(out)
