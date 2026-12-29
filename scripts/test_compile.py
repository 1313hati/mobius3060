#!/usr/bin/env python3
"""Try torch.compile on MOBIUS INT4 dequant+linear; compare speed and output."""
import json, statistics, sys, time, torch
import torch.nn.functional as F
from transformers import AutoModel
from pathlib import Path

MODEL = "/mnt/ssd/llmlab/models/mobius-1-flash-int4"
OUT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash/data/compile_test.json")
TEXT = ("Order 40-2217 was placed on 3 December by a customer in Hamburg for a grey desk lamp at 39 euros. "
        "It arrived on 9 December with a cracked shade. The customer needs it for a birthday on Saturday and asks "
        "for either an express replacement or a refund. The support agent has already confirmed the photo of the "
        "damage and the order number. The customer wrote: 'I want my money back today or a new lamp by Friday.' ") * 12
Q = {"team": {"type": "choice", "instructions": "Which team should answer?",
              "criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}},
     "upset": {"type": "noul", "instructions": "Is the customer upset?"}}

def main():
    torch.cuda.empty_cache()
    t0 = time.time()
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, device_map="cuda", extensions=False)
    print("loaded", round(time.time() - t0, 2), flush=True)
    # baseline
    model.decide(TEXT, Q)
    base = [model.decide(TEXT, Q) for _ in range(3)]
    base_t = []
    for _ in range(3):
        t0 = time.time(); model.decide(TEXT, Q); base_t.append(time.time() - t0)
    print("baseline median", round(statistics.median(base_t), 3), base_t, flush=True)

    import sys as _sys
    mods = [m for m in _sys.modules if m.endswith("mobius_quant") and "transformers_modules" in m]
    if not mods:
        mods = [m for m in _sys.modules if m.endswith("mobius_quant")]
    print("modules", mods, flush=True)
    qmod = _sys.modules[mods[0]]
    Int4 = qmod.Int4

    def int4_mm(x, packed, scale, out, group):
        pairs = packed.view(torch.uint8)
        steps = torch.stack([pairs & 15, pairs >> 4], -1).view(out, -1, group)
        w = ((steps.float() - 8) * scale[..., None].float()).flatten(1).to(x.dtype)
        return F.linear(x, w)

    compiled_mm = torch.compile(int4_mm, dynamic=True, fullgraph=False)
    orig_product = Int4.product

    def new_product(self, x, _=None):
        # on CUDA the original does one chunk: all rows at once
        return compiled_mm(x, self.weight_packed, self.weight_scale, self.out, self.group)

    Int4.product = new_product
    print("patched; compiling on first decide...", flush=True)
    t0 = time.time()
    out = model.decide(TEXT, Q)
    compile_s = time.time() - t0
    print("first compiled decide", round(compile_s, 2), "s", flush=True)

    def same(a, b):
        return abs(a["answers"]["team"]["probabilities"]["returns"] - b["answers"]["team"]["probabilities"]["returns"]) < 2e-2 and \
               abs(a["answers"]["upset"]["noul"] - b["answers"]["upset"]["noul"]) < 2e-2
    print("matches baseline:", same(out, base[0]), out["answers"], flush=True)
    runs = [model.decide(TEXT, Q) for _ in range(3)]
    ct = []
    for _ in range(3):
        t0 = time.time(); model.decide(TEXT, Q); ct.append(time.time() - t0)
    print("compiled median", round(statistics.median(ct), 3), ct, flush=True)
    rec = {"baseline_s": base_t, "compiled_first_s": compile_s, "compiled_s": ct,
           "baseline_median": statistics.median(base_t), "compiled_median": statistics.median(ct),
           "matches": same(out, base[0]), "output": out["answers"], "baseline": base[0]["answers"],
           "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print("saved", OUT)

if __name__ == "__main__":
    main()
