#!/usr/bin/env python3
"""Measure MOBIUS INT4 memory + load time across loading configurations on the 12 GB 3060."""
import json, sys, time, torch
from pathlib import Path
from transformers import AutoModel

ROOT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash")
PATHS = {"full": "/mnt/ssd/llmlab/models/mobius-1-flash-int4",
         "textonly": "/mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly"}
OUT = ROOT / "data/load_configs.json"
TEXT = ("Order 40-2217 was placed on 3 December by a customer in Hamburg for a grey desk lamp at 39 euros. "
        "It arrived on 9 December with a cracked shade. The customer needs it for a birthday on Saturday and asks "
        "for either an express replacement or a refund. The support agent has already confirmed the photo of the "
        "damage and the order number. The customer wrote: 'I want my money back today or a new lamp by Friday.' ") * 12
Q = {"team": {"type": "choice", "instructions": "Which team should answer?",
              "criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}},
     "upset": {"type": "noul", "instructions": "Is the customer upset?"}}
CONFIGS = [
 ("textonly_core", "textonly", False),
 ("textonly_4ext", "textonly", ["verify", "extract", "span", "relation"]),
 ("textonly_6ext", "textonly", True),
 ("full_core", "full", False),
 ("full_all6", "full", True),
]
recs = []
for name, which, ext in CONFIGS:
    torch.cuda.empty_cache()
    try:
        t0 = time.time()
        model = AutoModel.from_pretrained(PATHS[which], trust_remote_code=True, device_map="cuda", extensions=ext)
        load_s = time.time() - t0
        t1 = time.time()
        try:
            model.decide(TEXT, Q)
            first_decide = time.time() - t1
        except Exception as e:
            first_decide = None
        rec = {"config": name, "load_s": round(load_s, 2), "first_decide_s": round(first_decide, 2) if first_decide else None,
               "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
               "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
               "free_gib": round(torch.cuda.mem_get_info()[0] / 2**30, 2),
               "extensions": list(model.extensions.keys()) if model.extensions else [], "eyes": model.eyes is not None}
    except Exception as e:
        rec = {"config": name, "error": repr(e)[:400]}
    recs.append(rec); print(rec, flush=True)
    del model; torch.cuda.empty_cache()
OUT.write_text(json.dumps({"configs": recs}, indent=1) + "\n")
print("saved", OUT)
