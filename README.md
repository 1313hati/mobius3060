# MOBIUS-1 Flash INT4 on a single RTX 3060 12 GB

A decision model (not a chat model) on one consumer GPU: fused Triton INT4 matmul, a 2.84× faster code + agentic decision battery, 32K context, and 33 of 36 decisions correct on a 36-question llmlab battery.

- Model: [`vllm-sr/mobius-1-flash-INT4`](https://huggingface.co/vllm-sr/mobius-1-flash-INT4), Apache 2.0 — 6.4 GiB weights incl. vision, 7.94B language parameters (6.912B stored INT4, group size 32), 32 layers (8 full attention + 24 gated-delta), looped layers 4–16 run twice (44 effective layers), 262,144 native positions, but the request code caps state + longest question at 65,536 tokens.
- Hardware: Ryzen 7 3800X, 24 GB RAM (3×8 GB), 1× RTX 3060 12 GB (11.63 GiB usable), Linux.
- Article: [article.md](article.md) · X article: https://x.com/1101hati/article/ (link added at publish; see `x_publish_result.json` once committed)

## Results at a glance

| Test | Stock INT4 | This recipe |
| --- | ---: | ---: |
| One 2K-token decision (1275 input tokens) | 1.995 s | **1.467 s** (1.36×) |
| 64 questions behind one 2K text | 6.585 s | **5.995 s** (1.10×) |
| 256 questions behind one 2K text | 16.815 s | **15.129 s** (1.11×) |
| 36-question code + agentic battery | 25.37 s | **8.93 s** (2.84×) |
| Battery accuracy | 33/36 (91.7%) | **33/36 (91.7%)**, 36/36 decisions unchanged |
| Context ceiling on 12 GB | 16K (32K OOM) | **32K** (42.05 s, 756 tok/s, 5/5 facts, 10.94 GiB reserved) |
| Triton INT4 GEMM (1024×12288×4096) | 13.7 TFLOPS | **25.2 TFLOPS** (bit-exact on test GEMM) |

Battery breakdown: code 17/19 (89.5%), agentic 16/17 (94.1%); choice 10/10, yes/no 14/14, verify 4/4, score 1/1, **extract 4/7 (57.1%)** with ~0.999 confidence on wrong answers. Do not trust extract without a second check.

Memory after load (stock loader): text-only core 5.56 GiB (4.37 free), text-only + 4 text extensions 6.09 GiB, all six extensions 6.44 GiB, full model + vision 6.42 GiB core / 7.30 GiB all six. Symlink everything except `vision/` for text-only runs; load only the extensions you use.

## Recipe

```bash
# 1. Environment
python3 -m venv ~/.local/share/mobius-venv
~/.local/share/mobius-venv/bin/pip install "transformers>=5.17" torch pillow triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 2. Weights (~8 GB download)
hf download vllm-sr/mobius-1-flash-INT4 --local-dir /mnt/ssd/llmlab/models/mobius-1-flash-int4

# 3. Optional text-only view: symlink every file except vision/
mkdir -p /mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly
for f in /mnt/ssd/llmlab/models/mobius-1-flash-int4/*; do
  [ "$(basename "$f")" = vision ] && continue
  ln -s "$f" /mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly/
done
```

```python
import sys
sys.path.insert(0, "scripts")
from mobius_fast import load_mobius

model = load_mobius(
    "/mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly",
    extensions=["verify", "extract", "span", "relation"],  # or False for pure choice/noul/score
    rows_threshold=2048,   # Triton kernel <= 2048 rows, stock cuBLAS above
    chunk=4096,            # chunked text attention for long reads
)
out = model.decide(
    "My order came broken. I want my money back today.",
    {"team": {"type": "choice", "instructions": "Which team should answer?",
              "criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}},
     "upset": {"type": "noul", "instructions": "Is the customer upset?"}},
)
print(out)
```

What `load_mobius` patches, all in `scripts/mobius_opt.py` + `scripts/triton_int4_v2.py`:

1. **Adaptive Triton INT4 matmul** — `Int4.product` unpacks every 4-bit weight to BF16 and calls cuBLAS on every projection/layer/lap. The Triton kernel reads the packed int32 words, unpacks 8 nibbles per word once, applies the group-32 scale, casts to BF16 and does `tl.dot` with FP32 accumulation. Tile 128×128×64, 8 warps, 3 stages. Use it for ≤2,048 rows; above that stock cuBLAS is as fast or faster. Max probability delta vs stock on a 2K decision: 0.000963; same choice; battery decisions 36/36 identical.
2. **GQA-head-grouped SDPA** — 16 query heads against 4 KV heads expanded K/V to 16 heads (~500 MiB at 32K). One KV group (4 query heads / 1 KV head) at a time, same math, 4× smaller temporary.
3. **Chunked text attention (4,096 tokens)** — builds the K/V note in chunks, attends each query chunk against the full note, writes output chunks into a preallocated tensor. Per-token work and per-query softmax are unchanged; 2K/8K/16K probabilities matched stock exactly.
4. **`expandable_segments:True`** — without it 32K OOMs with 2.47 GiB reserved but unallocated; with it 32K passes (10.40 GiB allocated, 10.94 GiB reserved, 0.51 GiB free).

Context curve (text-only core, one state + 5 fact questions, all 5/5 correct):

| State tokens | Wall | Read tok/s | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: |
| 1,988 | 4.33 s | 459 | 6.60 GiB | 6.68 GiB |
| 7,953 | 9.97 s | 797 | 7.79 GiB | 7.93 GiB |
| 15,904 | 19.97 s | 796 | 8.57 GiB | 8.77 GiB |
| 31,807 | 42.05 s | 756 | 10.40 GiB | 10.94 GiB |
| 63,614 | OOM (needs 1000 MiB gated-delta projection) | — | — | — |

## What did not help / what is next

- `torch.compile` on the dequant linear: 2.073 → 1.738 s (−16%), exact output, 8.97 s cold compile. Fine, but the Triton kernel is better (1.467 s).
- `torch.compile` on attend/delta_rule/scaled/unit: 1.574 → 1.496 s on a warm fixed shape, but +11 s cold/recompile on the 15-scenario battery. Skip for agentic use.
- Compiling everything, FP8 on sm86, further quantisation, KV quantisation: not pursued; INT4 is the quality point (vendor: 99/100 answers same as BF16).
- 64K context: the stock GatedDelta.forward projects all tokens through `in_proj_qkv` at once; chunking that projection is the next step. 32K is the measured ceiling today.
- Not benchmarked: vLLM-SR server engine (ROCm docs / 24 GB BF16 path), vLLM/SGLang/llama.cpp (no native support yet), vision/PDF/video questions.

## Files

| Path | What |
| --- | --- |
| `article.md` | full structured article (~3,000 words, 7 figures) |
| `scripts/mobius_fast.py` | `load_mobius()` + demo |
| `scripts/mobius_opt.py` | patch_int4_triton, patch_sdpa_chunked, patch_chunked_attention |
| `scripts/triton_int4_v2.py` | Triton INT4 group-32 matmul kernel |
| `scripts/bench_questions_adaptive.py` | shared-read latency vs question count |
| `scripts/build_battery.py`, `scripts/run_battery.py` | 36-question code + agentic battery |
| `scripts/context_test.py` | 2K→64K retrieval + memory curve |
| `scripts/load_configs.py` | load/memory configuration table |
| `scripts/bench_triton_configs.py`, `test_triton_toy.py`, `test_compile.py` | kernel/compile ladder |
| `data/*.json` | all measured results |
| `cards/`, `plates/`, `photos/` | MONO FUTURIST + orange accent figures |
| `gen_art.py`, `make_blocks.py` | art prompts + X article block builder |

## Credits & licence

MOBIUS-1 Flash and the INT4 build: vLLM Semantic Router project (`vllm-sr`). Tools: PyTorch, Triton, Transformers. Measurements, optimisations and mistakes are mine — Valentyn Paziuk / @1101hati. MIT licence (see `LICENSE`); model weights keep their own Apache 2.0 licence.

Visual series: MONO FUTURIST + one accent colour per study. This study: orange. Next study: a new colour.
