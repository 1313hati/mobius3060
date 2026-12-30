# It decides, not chats: MOBIUS-1 Flash on a 12 GB 3060, 2.84× faster with 32K context

[image 1: cover: MOBIUS-1 Flash on one RTX 3060 12 GB — a decision model, a fused Triton INT4 kernel and 32K context.]

Most language models write sentences. MOBIUS-1 Flash reads once and answers questions about what it read: pick an option, say yes or no, score, extract, verify, name a relation. No chat, no essay, no wasted output tokens.

That makes it a different inference problem, and on one RTX 3060 12 GB it is a fascinating one. The weights fit. The output is free. The battle is time and memory.

I pushed the official INT4 build to the edge of this card. The result: a single 2K decision in **1.47 s**, a 36-question code and agentic battery **2.84× faster**, **32K context** on a 12 GB card, and **33 of 36 decisions right**. It fits — with two fixes and one honest wall at 64K.

Here is exactly how, what surprised me, and what you can copy today.

## What MOBIUS-1 Flash actually is

MOBIUS-1 Flash is a decision model from the vLLM Semantic Router project (vllm-sr on Hugging Face), Apache 2.0, released 28 December 2026. The INT4 build is **6.4 GiB** including the vision encoder, and **7.94B language parameters**, of which **6.912B are stored as 4-bit integers** in group-32 blocks.

The layout explains the speed and the limits:

- **32 layers: 8 full-attention and 24 gated-delta linear layers.** Every fourth layer is full attention; the rest use a gated delta rule with fixed-size memory. 16 query heads, 4 KV heads, head dimension 256.
- **Three loops of four layers run twice.** Layers 4–8, 8–12 and 12–16 each run two laps with the same weights. 32 layers of weights do the work of 44 effective layers.
- **One read, many answers.** The text passes through the network once. Every question then runs as a short stretch behind that read. Questions never see each other, and the text never sees a question.
- **Nine question types.** Choice, yes/no, score and set are pure core. Extract, span, verify and relation read text or PDF. Box reads images; track follows objects in video.

One detail matters in practice: the config advertises **262,144 positions**, but the decision request code caps state plus the longest question at **65,536 tokens** and refuses longer input rather than cutting it. On this 12 GB card the real ceiling turned out to be lower still.

[image 2: one_read: one read, many decisions — the architecture after one pass over the state.]

## Why this fits on a 12 GB card — if you load it right

The test machine is my usual modelbench box: Ryzen 7 3800X, 24 GB RAM in three 8 GB sticks, one RTX 3060 12 GB. The card reports 11.63 GiB usable.

BF16 weights are 15.7 GiB and cannot fit. The FP8 build is 9.2 GiB but targets Hopper-class GPUs; the 3060 has no FP8 tensor path. **INT4 is the only serious route**, and what you load beside it decides how much context you get:

| What I loaded | Loaded memory | Free after load | Vision | Extensions |
| --- | ---: | ---: | --- | --- |
| Text-only core | 5.56 GiB | 4.37 GiB | no | none |
| Text-only + 4 text extensions | 6.09 GiB | 3.76 GiB | no | verify, extract, span, relation |
| Text-only + all 6 extensions | 6.44 GiB | 3.42 GiB | no | all six |
| Full model, core only | 6.42 GiB | 3.68 GiB | yes | none |
| Full model + all 6 extensions | 7.30 GiB | 2.55 GiB | yes | all six |

The vision encoder costs about **0.86 GiB**, the four text extensions about **0.53 GiB**. For code or agentic work, make a text-only view: symlink every file except the vision folder, load only the extensions the run touches, and keep **4.37 GiB** free for context. That single decision is the difference between a comfortable run and a memory squeeze.

[image 3: int4_kernel: fused INT4 — reading nibbles and scales in one pass instead of unpacking to BF16.]

## The baseline: one read is fast, stock INT4 is not

With the stock model, a single 2K-token decision with five questions took **1.995 s**. Asking more questions about the same text costs much less than reading new text, because every question shares the read:

| Questions about one 2K-token text | Stock latency | Questions/s | Input tokens |
| ---: | ---: | ---: | ---: |
| 1 | 1.995 s | 0.50 | 1,275 |
| 8 | 2.341 s | 3.42 | 1,762 |
| 64 | 6.585 s | 9.72 | 5,827 |
| 128 | 8.983 s | 14.25 | 8,341 |
| 256 | 16.815 s | 15.22 | 15,593 |

The vendor reports **309 ms for 64 answers about one text on an AMD Instinct MI325X**. On the 3060 the stock path needs **6.585 s** for 64 — about 21× slower, which is what a data-centre GPU versus a 2021 consumer card looks like. Peak memory over the sweep was 8.17 GiB allocated and 10.93 GiB reserved at 256 questions; fragmentation already ate about 2 GiB.

Why is a 7.94B model with one read this slow? The stock Int4.product unpacks every projection to BF16 on every call: nibbles to a BF16 matrix, multiply by group scale, cast, then F.linear. The temporary is freed, but writing and reading it costs bandwidth on a 3060, and the GEMM that follows runs at about **13.7 TFLOPS** on the measured shape.

## Fix 1: let torch.compile fuse the unpack

The smallest change is a compiled wrapper around the stock dequant linear, dynamic shapes, same formula:

- Stock: **2.073 s** per single decision.
- Compiled: **1.738 s** — a 16% cut, probabilities identical on the test input.
- Cold compile: 8.97 s on the first decision, then cached in the process.

A real gain, but Inductor still materialises a BF16 weight for cuBLAS. The bandwidth bill stays.

## Fix 2: a fused Triton INT4 kernel

The bigger win is to **never materialise the BF16 weight at all**.

The packed weight is a tensor of int32 words. Each word holds eight consecutive INT4 values, low nibble first, and every group of 32 values has one BF16 scale. The dequantised value is (nibble − 8) × scale.

I wrote two Triton kernels. The first loaded each packed word eight times, once per value it contains. Correct, but slow: **8.9 TFLOPS** on a 1024×12288×4096 test GEMM against 13.7 for the stock path. The second loads each word once, unpacks its eight nibbles with shifts and masks, broadcasts the group scale to 32 values, casts to BF16 and feeds tl.dot with an FP32 accumulator. It is **bit-exact** against the reference on the test GEMM and reaches **25.2 TFLOPS** with a 128×128×64 tile and 8 warps.

Tile choice mattered: 128×128×64 with 8 warps hit 25.2 TFLOPS; 64×128×64 reached 22.6; 64×64×64 reached 22.8; 128×64×64 reached 21.0; 4-warp tiles ranged 12.7–22.8. On the full model the best setting brought a single decision from **2.072 s to 1.577 s** — 24% faster — with the same choice and a maximum probability difference of **0.000963**.

There is a crossover. When one call has tens of thousands of tokens, cuBLAS with a temporary BF16 weight is very efficient and the Triton kernel loses a few percent. So the recipe is **adaptive**: Triton when a linear sees 2,048 rows or fewer, stock cuBLAS above that. Best of both:

| Questions about one 2K token text | Stock | Adaptive Triton | Speed-up |
| ---: | ---: | ---: | ---: |
| 1 | 1.995 s | 1.467 s | 1.36× |
| 8 | 2.341 s | 2.001 s | 1.17× |
| 64 | 6.585 s | 5.995 s | 1.10× |
| 128 | 8.983 s | 8.046 s | 1.12× |
| 256 | 16.815 s | 15.129 s | 1.11× |

The biggest gain is not in that single-state sweep. It is in the **36-question code and agentic battery**, where every scenario is a different text and many calls have small token counts: question-only passes, verification bits, adapters. The same battery took **25.37 s stock and 8.93 s adaptive** — **2.84× faster**. Accuracy did not move: 33/36 before and after, all 36 decisions unchanged, probabilities matching to the same tolerance. Peak reserved memory at 256 questions also dropped from 10.93 to **9.87 GiB** because there is no BF16 temporary to fragment the cache.

[image 4: speed: the speed ladder from stock 2.07 s to 1.47 s per decision.]

## What else I tried for speed

- **Compiling attend, delta_rule, scaled and unit.** Another 5% on a warm fixed-shape call (1.574 → 1.496 s, probabilities within 0.0007) — but on the 15-scenario battery with varied lengths it added about **11 s of cold compilation**. Great for a long-running server with stable shapes; skip it for agentic use.
- **More questions per read.** Batching amortises the read, but it does not change the kernel crossover. The adaptive rule is what keeps 64–256 question calls at or slightly better than stock.
- **Lower precision or KV quantisation.** Not pursued. The official INT4 build is the quality point I wanted to keep: the vendor says 99 of 100 answers match BF16, and my battery agrees. Going lower would change what the model decides.
- **Not tested:** the vLLM-SR server engine (its install targets ROCm and a 24 GB BF16 path), vLLM/SGLang/llama.cpp (native support is still an open request), and FP8 on Ampere consumer cards.

## The context cliff: 16K → 32K after three fixes

The 262,144-token config is the first surprise. The second is that the stock code runs out of memory at **32K on this card**, dying while allocating 504 MiB for a query projection — with 2.47 GiB reserved but unallocated. Three separate issues were hiding there:

1. **GQA expansion in text attention.** The full-attention layers have 16 query heads and 4 KV heads. PyTorch's scaled_dot_product_attention with enable_gqa expands K and V for all 16 query heads; at 32K that is hundreds of MiB materialised for nothing. Running one KV head group at a time (4 query heads against 1 KV head) computes the same per-head attention and cuts the temporary by 4×.
2. **Full-sequence projections in attention.** The stock Attention.forward projects the entire text through q, k, v and output at once. I added a chunked text branch (4,096 tokens at a time): chunked K/V build the note, chunked Q attends against the full note, chunked output writes into a preallocated tensor. Per-token work and per-query softmax are unchanged; **2K, 8K and 16K probabilities matched stock exactly**. This cut the 16K peak from 9.33 to **8.77 GiB** reserved.
3. **Fragmentation.** That still left 32K OOM by about 500 MiB, with 2.47 GiB reserved but unallocated — a fragmentation problem, not a shortage. Setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True fixed it.

With all three, **32K runs**: 42.05 s for the read, 756 token/s, all five planted facts correct, 10.40 GiB allocated and 10.94 GiB reserved of 11.63 GiB — **0.51 GiB left**. 64K still fails: it asks for a **1000 MiB** projection buffer from the gated-delta in_proj, which is not chunked in this implementation. That is the next optimisation.

| State tokens | Wall | Read tokens/s | Facts correct | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,988 | 4.33 s | 459 | 5/5 | 6.60 GiB | 6.68 GiB |
| 7,953 | 9.97 s | 797 | 5/5 | 7.79 GiB | 7.93 GiB |
| 15,904 | 19.97 s | 796 | 5/5 | 8.57 GiB | 8.77 GiB |
| 31,807 | 42.05 s | 756 | 5/5 | 10.40 GiB | 10.94 GiB |

The retrieval test plants four facts at roughly 15%, 40%, 65% and 90% of a synthetic logistics document and asks five core questions: a choice, three yes/no checks and a distractor no. All were correct at every length. The 32K probabilities were still high — 0.994 for the clearance code, 0.997 for the retention period — though more spread than at 2K. Read speed plateaus around 800 tokens/s from 8K upward, which is the BF16 compute rate of the 3060 through 44 effective layers; 2K is lower because fixed overhead is a larger share.

[image 5: context_ladder: 2K to 32K on a 12 GB card — chunked GQA attention and expandable segments.]

## Can it do code and agent work? 33 of 36 decisions right

I built a 36-question battery across 15 scenarios — 19 code questions and 17 agentic questions, all scored against fixed ground truth. It is my own battery, not the vendor's 1,071-question Decision Bench. The vendor reports 92.3% for INT4 on its benchmark; the headline here is a different sample aimed at coding and agent use.

| Group | Correct | Accuracy |
| --- | ---: | ---: |
| Code (bug review, patch choice, API choice, traceback extraction, code verify, refactor) | 17/19 | 89.5% |
| Agentic (tool routing, escalation, plan choice, tool-output verify, log extraction) | 16/17 | 94.1% |
| All | 33/36 | **91.7%** |

By question type the split is sharper than the headline:

| Type | Correct | What it showed |
| --- | ---: | --- |
| Choice | 10/10 | Picked the right buggy function, patch, API, next tool and next action every time. |
| Yes/No | 14/14 | Correct on off-by-one review, policy gates, destructive-command escalation and permission questions. |
| Verify | 4/4 | Flagged unsupported code and test claims; accepted supported code and deployment claims. |
| Score | 1/1 | Right severity bucket. |
| Extract | 4/7 | The weak spot: wrong line number, wrong exception class, failed to count two failed tests from a JSON array. |

The failures are useful. Asked for the exception class in a traceback it returned amount (the missing key) instead of KeyError. Asked for the source line inside parse_row it returned 8 instead of 87. Asked how many tests failed from a JSON array it returned no value. Its internal found probability was **0.998–1.0** on those wrong answers. Overall, mean confidence on correct answers was **0.973**, and on wrong answers **0.999**.

**That is the most important practical warning in this whole study:** confidence is not a safety net for extraction errors. Gate extract with a second check for code or agent use.

For agentic work the pattern is encouraging. The model knew to inspect production logs before editing, when a destructive glob needed user confirmation, when a missing permission blocked a restart, which tool to call next when parser.py had not been read, and whether a tool's output supported the agent's claim. Those are exactly the cheap routing, escalation and verification decisions an agent makes many times per task — and the adaptive kernel makes them **2.84× cheaper** than stock.

[image 6: battery: 36 code and agentic decisions — 33 right, extract is the weak spot.]

## What fits on the card

Text-only core INT4 is 5.56 GiB. Four text extensions add 0.53 GiB. All six add 0.88 GiB. The vision encoder adds about 0.86 GiB. Strip what the run does not use — especially vision for text-only work — and the free memory goes straight into context. On this card the full model plus all six extensions still loads, but leaves only 2.55 GiB; text-only plus four extensions leaves 3.76 GiB, which is the sweet spot for code and agentic runs.

[image 7: extensions: what fits — core, extensions and vision cost different amounts of the 12 GB.]

## The recipe you can copy

The complete recipe, data and scripts are live here: **https://github.com/1313hati/qwen4-uncensored-3060/tree/mobius-1-flash-3060**

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install "transformers>=5.17" torch pillow triton
hf download vllm-sr/mobius-1-flash-INT4 --local-dir mobius-1-flash-int4
```

Make a text-only directory of symlinks to every file except the vision folder, then load with only the extensions you need, the adaptive Triton kernel and chunked attention:

```python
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

On this machine that gives **1.47 s** for a single 2K decision, **6.0 s** for 64 questions behind the same text, **8.9 s** for the whole 36-question battery, and **32K context** with **0.51 GiB left**. Keep the context at or below 32K, batch questions behind one read, strip the vision encoder when you do not use it, and never trust extract without a second check.

## What I did not test

- **64K context is not done.** It OOMs on a 1000 MiB gated-delta projection; chunking GatedDelta.forward's projections is the next experiment.
- **The battery is mine.** 36 questions across 15 scenarios, not a replacement for the vendor's 1,071-question Decision Bench. It measures code and agentic decision behaviour, not generation, because this model does not generate prose.
- **Images, PDFs and video (box, track) were loaded but not benchmarked.** The vision encoder was deliberately unloaded for the text runs.
- **Serving engines were not benchmarked.** vLLM-SR, vLLM, SGLang and llama.cpp are untested here; the scripts use the official Transformers trust_remote_code path.
- **One machine.** One RTX 3060 12 GB, Ryzen 7 3800X, 24 GB RAM, Linux. Your absolute numbers will vary with clocks and desktop VRAM.

## The bottom line

MOBIUS-1 Flash is not a smaller chatbot. It is a **decision engine** that fits in 6.4 GiB and answers dozens of questions from one read. On a 12 GB RTX 3060 the stock INT4 path is held back by a BF16 unpack and a fragmented attention buffer. A fused Triton kernel and three memory fixes turn it into something genuinely useful: **1.47 s per decision, 2.84× faster agent batches, 32K context, 33 of 36 code and agentic decisions right**.

Use it for routing, escalation and verification. Double-check its extractions. And if you push past 32K, tell me what breaks first.

Thanks to the vLLM Semantic Router team for MOBIUS-1 Flash and the INT4 build, to the Triton and PyTorch teams for the tools that made the fused kernel and the attention fixes practical, and to everyone measuring local models on hardware they own.

[image 8: limits: the weight ceiling — 32K leaves 0.51 GiB; 64K asks for another 1 GB projection.]
