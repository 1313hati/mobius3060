#!/usr/bin/env python3
"""Patch MOBIUS Int4.product with the Triton v2 kernel; verify parity and measure speed."""
import json, statistics, sys, time, torch
from transformers import AutoModel
from pathlib import Path
sys.path.insert(0, "/home/hati/code/llmlab/research-log/mobius-1-flash/scripts")
from triton_int4_v2 import int4_mm2

MODEL = "/mnt/ssd/llmlab/models/mobius-1-flash-int4"
OUT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash/data/triton_model.json")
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
    model.decide(TEXT, Q)
    bt = []
    for _ in range(3):
        t0 = time.time(); base = model.decide(TEXT, Q); bt.append(time.time() - t0)
    print("baseline", round(statistics.median(bt), 3), [round(x, 3) for x in bt], flush=True)
    mods = [m for m in sys.modules if m.endswith("mobius_quant")]
    qmod = sys.modules[mods[0]]
    Int4 = qmod.Int4
    configs = [(128, 128, 64, 8), (128, 64, 64, 8), (64, 128, 64, 8), (128, 128, 64, 4), (64, 64, 64, 8)]
    recs = []
    for (bm, bn, bk, nw) in configs:
        def product(self, x, _=None, bm=bm, bn=bn, bk=bk, nw=nw):
            return int4_mm2(x, self.weight_packed, self.weight_scale, self.out, self.group,
                            block_m=min(bm, max(16, x.reshape(-1, x.shape[-1]).shape[0])), block_n=bn, block_k=bk, num_warps=nw)
        Int4.product = product
        t0 = time.time(); out = model.decide(TEXT, Q); first = time.time() - t0
        p0 = base["answers"]["team"]["probabilities"]["returns"]; p1 = out["answers"]["team"]["probabilities"]["returns"]
        u0 = base["answers"]["upset"]["noul"]; u1 = out["answers"]["upset"]["noul"]
        ts = []
        for _ in range(3):
            t0 = time.time(); model.decide(TEXT, Q); ts.append(time.time() - t0)
        med = statistics.median(ts)
        rec = {"config": f"{bm}x{bn}x{bk} w{nw}", "first_s": round(first, 3), "median_s": round(med, 3),
               "runs": [round(x, 3) for x in ts], "max_prob_diff": round(max(abs(p0-p1), abs(u0-u1)), 6),
               "choice_same": out["answers"]["team"]["choice"] == base["answers"]["team"]["choice"],
               "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        recs.append(rec); print(rec, flush=True)
    # restore baseline output comparison
    outd = {"baseline_s": bt, "baseline_median": statistics.median(bt), "configs": recs,
            "baseline_answer": base["answers"]}
    OUT.write_text(json.dumps(outd, indent=1) + "\n")
    print("saved", OUT)

if __name__ == "__main__":
    main()
