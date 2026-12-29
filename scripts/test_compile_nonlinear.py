#!/usr/bin/env python3
"""Test torch.compile on the non-linear parts of MOBIUS (attend, delta_rule, norms) on top of Triton Int4."""
import json, statistics, sys, time, torch
from transformers import AutoModel
from pathlib import Path
sys.path.insert(0, "/home/hati/code/llmlab/research-log/mobius-1-flash/scripts")
from triton_int4_v2 import int4_mm2

MODEL = "/mnt/ssd/llmlab/models/mobius-1-flash-int4"
OUT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash/data/compile_nonlinear.json")
TEXT = ("Order 40-2217 was placed on 3 December by a customer in Hamburg for a grey desk lamp at 39 euros. "
        "It arrived on 9 December with a cracked shade. The customer needs it for a birthday on Saturday and asks "
        "for either an express replacement or a refund. The support agent has already confirmed the photo of the "
        "damage and the order number. The customer wrote: 'I want my money back today or a new lamp by Friday.' ") * 12
Q = {"team": {"type": "choice", "instructions": "Which team should answer?",
              "criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}},
     "upset": {"type": "noul", "instructions": "Is the customer upset?"}}

def med3(model):
    ts = []
    for _ in range(3):
        t0 = time.time(); out = model.decide(TEXT, Q); ts.append(time.time() - t0)
    return statistics.median(ts), ts, out

def main():
    torch.cuda.empty_cache()
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, device_map="cuda", extensions=False)
    qmod = sys.modules[[m for m in sys.modules if m.endswith("mobius_quant")][0]]
    Int4 = qmod.Int4
    Int4.product = lambda self, x, _=None: int4_mm2(x, self.weight_packed, self.weight_scale, self.out, self.group,
                                                     block_m=min(128, max(16, x.reshape(-1, x.shape[-1]).shape[0])), block_n=128, block_k=64, num_warps=8)
    nmod = [m for m in sys.modules if m.endswith("mobius_network")][0]
    nm = sys.modules[nmod]
    model.decide(TEXT, Q)
    t0, ts, base = med3(model)
    print("triton only", round(t0, 3), [round(x,3) for x in ts], flush=True)
    recs = [{"stage": "triton_only", "median_s": t0, "runs": ts}]
    # compile attend
    for stage, names in [("+attend", ["attend"]), ("+delta_rule", ["delta_rule"]), ("+scaled+unit", ["scaled", "unit"])]:
        try:
            for n in names:
                setattr(nm, n, torch.compile(getattr(nm, n), dynamic=True))
            t1 = time.time(); out = model.decide(TEXT, Q); first = time.time() - t1
            t2, ts2, out2 = med3(model)
            diff = max(abs(base["answers"]["team"]["probabilities"]["returns"] - out2["answers"]["team"]["probabilities"]["returns"]),
                       abs(base["answers"]["upset"]["noul"] - out2["answers"]["upset"]["noul"]))
            print(stage, "first", round(first,2), "median", round(t2,3), "maxdiff", round(diff,6), flush=True)
            recs.append({"stage": stage, "first_s": first, "median_s": t2, "runs": ts2, "max_prob_diff": diff})
        except Exception as e:
            print(stage, "ERR", repr(e)[:300], flush=True)
            recs.append({"stage": stage, "error": repr(e)[:300]})
    OUT.write_text(json.dumps({"recs": recs}, indent=1) + "\n")

if __name__ == "__main__":
    main()
