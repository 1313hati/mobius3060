# It decides, not chats: MOBIUS-1 Flash on a 12 GB 3060, 2.84× faster with 32K context

[image 1: cover: MOBIUS-1 Flash on one RTX 3060 12 GB — a decision model, a fused Triton INT4 kernel and 32K context.]

Most language models write sentences. MOBIUS-1 Flash reads once, then answers many typed questions about what it read: choose an option, answer yes or no, give a score, extract a value, mark spans, verify a claim, name a relation. It never writes a sentence. A 9B-class model that makes decisions is a different inference problem from a chat model, and on a single RTX 3060 12 GB it behaves differently too: the weights are small enough to fit, the output is zero tokens, and the hard part is how the stock INT4 path spends its time and where 12 GB of memory runs out.

This is the measured story of pushing MOBIUS-1 Flash INT4 to the edge of this machine: a fused Triton kernel that makes a code and agentic decision battery 2.84× faster, a 32K context pass after fixing a hidden fragmentation wall, the 64K wall that remains, and 33 of 36 code and agentic decisions correct. Everything is in the recipe repository so you can rerun it.

## What MOBIUS-1 Flash actually is

MOBIUS-1 Flash comes from the vLLM Semantic Router project (vllm-sr on Hugging Face), Apache 2.0, released 28 December 2026. The INT4 build I used carries 6.4 GiB of weights including the language and vision parts, and 7.94B language parameters, 6.912B of them stored as 4-bit integers in group-32 blocks. The rest of the layout matters for inference:

- **32 layers, 8 full-attention and 24 gated-delta linear layers.** Every fourth layer is full attention; the other three use a gated delta rule with a fixed-size memory. Attention has 16 query heads and 4 KV heads with head dimension 256; the context limit in the config is 262,144.
- **Three loops of four layers run twice.** Layers 4–8, 8–12 and 12–16 each run two laps with the same weights, a half-step update each time. 32 layers of weights work 44 layers deep.
- **One read, many answers.** The text runs through the network once. Every question then runs as a short stretch behind that read, using the notes left by the text; questions never see each other and the text never sees a question.
- **Nine question types, six extension adapters.** Choice, Yes/No, Score and Set are pure core. Extract, Span, Verify and Relation read text (and PDF); Box reads images; Track follows objects in video.

There is a detail I hit early: although the model config says 262,144 positions, the decision request code caps state plus the longest question at 65,536 tokens and refuses longer input instead of cutting it. So “262K context” is a model capability, while this study's practical range is whatever fits in 12 GB up to that 65,536-token request limit.

[image 2: one_read: one read, many decisions — the architecture after one pass over the state.]

## The 12 GB problem: what fits, and what does not

The test machine is the same box I use for the modelbench: Ryzen 7 3800X, 24 GB RAM in three 8 GB sticks, one RTX 3060 12 GB. The card reports 11.63 GiB usable. BF16 weights are 15.7 GiB and cannot fit. The FP8 build is 9.2 GiB but is aimed at Hopper-class GPUs; the 3060 has no FP8 tensor path. The INT4 build is the only serious route, and it fits with room for the context cache only if I am careful about what I load.

Loading the model is not one number. I measured five configurations with the stock loader, fresh process each time; load time varied with disk cache, but the allocated memory after loading did not:

| Configuration | Loaded memory | Free after load | Vision encoder | Extensions |
| --- | ---: | ---: | --- | --- |
| Text-only core | 5.56 GiB | 4.37 GiB | no | none |
| Text-only + 4 text extensions | 6.09 GiB | 3.76 GiB | no | verify, extract, span, relation |
| Text-only + all 6 extensions | 6.44 GiB | 3.42 GiB | no | all six |
| Full model, core only | 6.42 GiB | 3.68 GiB | yes | none |
| Full model + all 6 extensions | 7.30 GiB | 2.55 GiB | yes | all six |

The vision encoder costs about 0.86 GiB and the four text extensions about 0.53 GiB. For a text-only code or agentic run the right setup is a text-only model directory: symlink every file except the vision folder, load with only the extensions the run touches, and keep 4.37 GiB for the context. Vendor material quotes 9.4 GiB for all six extensions on a 12 GB card; on this box the stock PyTorch loader measured 7.30 GiB allocated and 8.48 GiB reserved after the first decision. Either way it fits, but the difference between 5.56 and 7.30 GiB is the difference between comfortable context and a memory squeeze.

[image 3: int4_kernel: fused INT4 — reading nibbles and scales in one pass instead of unpacking to BF16.]

## Baseline: the stock INT4 path

With the stock model, a single 2K-token decision about a five-question state took 1.995 s. Asking more questions about the same text costs much less than reading new text, because every question shares the read:

| Questions about one 2K-token text | Stock latency | Questions/s | Input tokens |
| ---: | ---: | ---: | ---: |
| 1 | 1.995 s | 0.50 | 1,275 |
| 8 | 2.341 s | 3.42 | 1,762 |
| 64 | 6.585 s | 9.72 | 5,827 |
| 128 | 8.983 s | 14.25 | 8,341 |
| 256 | 16.815 s | 15.22 | 15,593 |

The vendor's headline for 64 answers about one text is 309 ms on one MI325X. On this 3060 the stock path needs 6.585 s for 64 — about 21× slower, which is what a modern data-centre GPU versus a 2021 consumer card looks like. Peak memory over that sweep was 8.17 GiB allocated and 10.93 GiB reserved at 256 questions; fragmentation already ate about 2 GiB.

Why is a 7.94B model with a single read so slow? Profiling one decision shows the fused dequant linear is not the only cost, but the stock dequantisation is the first thing to fix. In mobius_quant.py, Int4.product takes the packed INT4 weight, unpacks it to a BF16 matrix with bit operations, multiplies by the group scale, casts to BF16 and calls F.linear. Every projection, every layer, every loop lap does this again. The BF16 matrix is only a temporary, but writing and reading it costs bandwidth on a 3060, and the GEMM that follows is cuBLAS running at about 13.7 TFLOPS on the measured shape.

## Optimisation 1: torch.compile on the dequant linear

The simplest optimisation is to replace the Python unpack stack with a compiled function that fuses it before the matrix multiply. I patched Int4.product with a torch.compile wrapper around the same formula, dynamic shapes, and measured:

- Stock: 2.073 s per single decision.
- Compiled: 1.738 s per decision, a 16% cut, output probabilities identical on the test input.
- Cold compile: 8.97 s on the first decision, then cached in the process.

That is a real gain, but a modest one. Inductor still materialises a BF16 weight for cuBLAS, so the bandwidth bill for the unpack remains.

## Optimisation 2: a fused Triton INT4 kernel

The bigger win is to never materialise the BF16 weight at all. The packed weight is a tensor of int32 words; each word holds eight consecutive INT4 values, low nibble first, and every group of 32 values has one BF16 scale. The dequantised value is (nibble − 8) × scale.

I wrote two Triton kernels. The first loaded each packed word eight times, once per value it contains; it was correct but slow, 8.9 TFLOPS on a 1024×12288×4096 test GEMM against 13.7 for the stock path. The second loads each word once, unpacks its eight nibbles with shifts and masks, broadcasts the group scale to 32 values, casts the result to BF16 and feeds tl.dot with an FP32 accumulator. It is bit-exact against the reference on the test GEMM and reaches 25.2 TFLOPS with a 128×128×64 tile and 8 warps.

Tile choice mattered: 128×128×64 with 8 warps hit 25.2 TFLOPS, 64×128×64 reached 22.6, 64×64×64 reached 22.8, 128×64×64 reached 21.0; 4-warp tiles ranged from 12.7 to 22.8 depending on the tile. On the full model the best configuration brought a single decision from 2.072 s to 1.577 s — 24% faster — with the same choice and a maximum probability difference of 0.000963.

There is a crossover. When one call has tens of thousands of tokens (many questions or a long read), cuBLAS with a temporary BF16 weight gets very efficient and the Triton kernel loses a few percent. So the recipe is adaptive: use the Triton kernel when a linear sees 2,048 rows or fewer, keep the stock path above that. The result is the best of both:

| Questions about one 2K-token text | Stock | Adaptive Triton | Speed-up |
| ---: | ---: | ---: | ---: |
| 1 | 1.995 s | 1.467 s | 1.36× |
| 8 | 2.341 s | 2.001 s | 1.17× |
| 64 | 6.585 s | 5.995 s | 1.10× |
| 128 | 8.983 s | 8.046 s | 1.12× |
| 256 | 16.815 s | 15.129 s | 1.11× |

The largest gain is not in this single-state sweep. It is in the 36-question code and agentic battery, where every scenario is a different text and many calls have small token counts (question-only passes, verification bits, adapters). The same battery took 25.37 s with the stock path and 8.93 s with the adaptive Triton patch: 2.84× faster. Accuracy did not move: 33/36 before and 33/36 after, all 36 decisions unchanged, and the calibrated probabilities matched to the same tolerance. Peak reserved memory at 256 questions also dropped from 10.93 to 9.87 GiB because there is no BF16 temporary to fragment the cache.

[image 4: speed: the speed ladder from stock 2.07 s to 1.47 s per decision.]

## What else I tried for speed

- **torch.compile on the non-linear parts.** Compiling attend, delta_rule, scaled and unit saved another 5% on a warm fixed-shape call (1.574 → 1.496 s, probabilities within 0.0007), but on the 15-scenario battery with varied lengths it added about 11 s of cold compilation and recompilation. Not worth it for agentic use; good only for a long-running server with stable shapes.
- **Larger batch sizes.** More questions amortise the read, but they do not change the kernel crossover; the adaptive rule above is what keeps 64–256 question calls at or slightly better than stock.
- **Compiling everything.** Not pursued; the linear kernel is already at 25.2 TFLOPS, near the practical BF16 rate of this card, and the remaining time is attention and gated-delta work.
- **No further quantisation.** The official INT4 build is the quality point I wanted to keep. Going to lower bits or quantising the KV cache would change what the model decides; the 33/36 battery and 99/100 BF16 agreement claim belong to the INT4 build. I did not quantise anything further.
- **Not tested:** the vLLM-SR server engine (its install path targets ROCm in the model card and a BF16 engine that needs 24 GB), native vLLM/SGLang/llama.cpp support is still an open request, and FP8 is the wrong format for ampere consumer cards.

## Context lengths: 32K fits, 64K is the next wall

The 262,144-token config is the first surprise; the second is that the stock code runs out of memory at 32K on this card. At 32K tokens the stock path died trying to allocate 504 MiB for a query projection, with 2.47 GiB reserved but unallocated. There were two separate problems:

1. **GQA expansion in text attention.** The full-attention layers have 16 query heads and 4 KV heads. PyTorch's scaled_dot_product_attention with enable_gqa expands K and V for all 16 query heads; at 32K that is hundreds of MiB materialised for nothing. Running one KV head group at a time (4 query heads against 1 KV head) computes the same per-head attention and cuts the temporary by 4×.
2. **Full-sequence projections in the attention layers.** The stock Attention.forward projects the entire text through q, k, v and output at once. I added a chunked text branch (4,096 tokens at a time) for fresh reads: chunked k/v build the note, chunked q attends against the full note, chunked output projection writes into a preallocated output. Per-token work and per-query softmax are unchanged; small-context probabilities were identical before and after. This cut the 16K peak from 9.33 to 8.77 GiB reserved.

That still left 32K OOM by about 500 MiB, with 2.47 GiB reserved but unallocated — fragmentation, not a real shortage. With PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, 32K runs comfortably enough: 42.05 s, 756 token/s for the read, all five planted facts correct, 10.40 GiB allocated and 10.94 GiB reserved of 11.63 GiB, leaving 0.51 GiB. 64K still fails: it asks for a 1000 MiB projection buffer from the gated-delta in_proj, which is not chunked in this implementation. That is the next optimisation to try; 32K is the measured ceiling today.

| Context tokens | Wall | Read tokens/s | Facts correct | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,988 | 4.33 s | 459 | 5/5 | 6.60 GiB | 6.68 GiB |
| 7,953 | 9.97 s | 797 | 5/5 | 7.79 GiB | 7.93 GiB |
| 15,904 | 19.97 s | 796 | 5/5 | 8.57 GiB | 8.77 GiB |
| 31,807 | 42.05 s | 756 | 5/5 | 10.40 GiB | 10.94 GiB |

[image 5: context_ladder: 2K to 32K on a 12 GB card — chunked GQA attention and expandable segments.]

The retrieval test plants four facts at roughly 15%, 40%, 65% and 90% of a synthetic logistics document and asks five core questions: a choice, three yes/no checks and a distractor no. All were correct at every length; the 32K probabilities were still high (for example 0.994 for the clearance code and 0.997 for the retention period), though more spread than at 2K. The read speed plateaus around 800 tokens/s from 8K upward, which is the BF16 compute rate of the 3060 doing about 25 GFLOP per token through 44 effective layers; 2K is lower because fixed overhead and setup are a larger share.

## Code and agentic work: 33 of 36 decisions

I built a 36-question battery across 15 scenarios, 19 code questions and 17 agentic questions, all scored against fixed ground truth. It is an original llmlab battery, not the vendor's Decision Bench; the vendor reports 92.3% on its 1,071-question benchmark for INT4, and this battery is a different sample aimed at coding and agent use.

| Group | Correct | Accuracy |
| --- | ---: | ---: |
| Code (bug review, patch choice, API choice, traceback extraction, code verify, refactor) | 17/19 | 89.5% |
| Agentic (tool routing, escalation, plan choice, tool-output verify, log extraction) | 16/17 | 94.1% |
| All | 33/36 | 91.7% |

By question type the split is sharper than the headline:

| Type | Correct | What it showed |
| --- | ---: | --- |
| Choice | 10/10 | Picked the right buggy function, patch, API, next tool and next action every time. |
| Yes/No | 14/14 | Correct on off-by-one review, policy gates, destructive-command escalation and permission questions. |
| Verify | 4/4 | Correctly flagged an unsupported code claim, an unsupported test claim, and accepted supported code and deployment claims. |
| Score | 1/1 | Right severity bucket. |
| Extract | 4/7 | The weak spot: read the wrong number in a traceback line, took amount as the exception class, and failed to count two failed tests from a JSON array. |

The failures are useful. In the traceback scenario, asked for the exception class it returned amount (the missing key) instead of KeyError; asked for the source line inside parse_row it returned 8 instead of 87; asked how many tests failed from a JSON array it returned no value. The internal found probability was about 0.998–1.0 on those wrong answers. Overall, mean confidence on correct answers was 0.973 and on wrong answers 0.999 — the model's confidence is not a safety net for extraction errors, and extract is the one type I would gate with a second check for code or agent use.

For agentic work the pattern is encouraging: the model distinguished when to inspect production logs before editing, when a destructive glob required user confirmation, when a missing permission blocked a restart, which tool to call next when parser.py had not been read, and whether a tool's output supported the agent's claim. Those are exactly the cheap routing, escalation and verification decisions an agent makes many times per task, and on this box the adaptive kernel makes them 2.84× cheaper than the stock path.

[image 6: battery: 36 code and agentic decisions — 33 right, extract is the weak spot.]

## The recipe

The complete recipe, data and scripts are in the repository: https://github.com/1313hati/qwen4-uncensored-3060/tree/mobius-1-flash-3060. The short version:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install "transformers>=5.17" torch pillow triton
hf download vllm-sr/mobius-1-flash-INT4 --local-dir mobius-1-flash-int4
```

For text-only work make a text-only directory of symlinks to every file except the vision folder; that saves 0.86 GiB. Then load with the extensions the run actually needs, apply the adaptive Triton kernel and the chunked attention branch, and call decide:

```python
import torch
from transformers import AutoModel
from scripts.mobius_opt import patch_int4_triton, patch_sdpa_chunked, patch_chunked_attention

model = AutoModel.from_pretrained(
    "mobius-1-flash-int4-textonly", trust_remote_code=True, device_map="cuda",
    extensions=["verify", "extract", "span", "relation"])
patch_int4_triton(rows_threshold=2048)
patch_sdpa_chunked()
patch_chunked_attention(chunk=4096)

out = model.decide(text, questions)
```

On this machine the recipe gives 1.47 s for a single 2K-token decision, 6.0 s for 64 questions behind the same text, 8.9 s for the whole 36-question battery, and 32K context with 0.51 GiB left on the card. Keep context at or below 32K, keep questions batched behind one read, strip the vision encoder when you do not use it, and do not trust extract without a second check.

[image 7: extensions: what fits — core, extensions and vision cost different amounts of the 12 GB.]

## Limits, credits and what I did not test

- **Context ceiling:** 32K is the measured pass; 64K OOMs on a 1000 MiB gated-delta projection. Chunking GatedDelta.forward's projections is the next experiment.
- **Quality scope:** the battery is 36 questions of my own; it is not a replacement for the vendor's 1,071-question Decision Bench. It measures code and agentic decision behaviour, not generation quality, because this model does not generate prose.
- **Modalities not benchmarked:** images, PDFs and video (Box, Track) were loaded in the full configuration but not evaluated here. The vision encoder was deliberately unloaded for the text runs.
- **Engine coverage:** vLLM-SR serving, vLLM, SGLang and llama.cpp were not benchmarked; the INT4 scripts here use the official Transformers trust_remote_code path.
- **Hardware:** one RTX 3060 12 GB, Ryzen 7 3800X, 24 GB RAM (three 8 GB sticks), Linux. Your absolute numbers will vary with GPU clocks and desktop VRAM.

Thanks to the vLLM Semantic Router team for MOBIUS-1 Flash and the INT4 build, to the Triton and PyTorch teams for the tools that made the fused kernel and the attention fixes practical, and to everyone measuring local models on hardware they own.

Visual series: MONO FUTURIST + one accent colour per study. This study's accent is orange; the next study gets a new colour.

[image 8: limits: the weight ceiling — 32K leaves 0.51 GiB; 64K asks for another 1 GB projection.]
