#!/usr/bin/env python3
"""Load text-only MOBIUS INT4 with four text extensions; sanity check each extension type."""
import json, sys, time, torch
from transformers import AutoModel
MODEL = "/mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly"
torch.cuda.empty_cache(); t0 = time.time()
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, device_map="cuda",
                                  extensions=["verify", "extract", "span", "relation"])
print("loaded", round(time.time()-t0, 2), "s; alloc", round(torch.cuda.memory_allocated()/2**30,2),
      "reserved", round(torch.cuda.memory_reserved()/2**30,2), "free", round(torch.cuda.mem_get_info()[0]/2**30,2),
      "GiB; extensions", list(model.extensions.keys()), "eyes", model.eyes is not None, flush=True)
sale = ("Tidewell Optics in Hamburg has sold 12 microscopes to Halden Instruments for 18,640 euros in all. They leave on "
        "8 January and arrive by 15 January 2027. Ask Jana Voss about the papers: +49 40 66969 123, j.voss@example.org.")
tests = [
 ("extract", sale, {"total": {"type": "extract", "instructions": "The total amount", "value": "number"}}),
 ("span", sale, {"private": {"type": "span", "criteria": {"person": "A person's name", "phone": "A phone number", "email": "An e-mail address"}}}),
 ("relation", sale, {"where": {"type": "relation", "head": "Tidewell Optics", "tail": "Hamburg"}}),
 ("verify", {"context": "The old Elbe Tunnel in Hamburg opened in 1911. It is 426 metres long and lies 24 metres below the surface. Four large lifts carry people and vehicles down to it.",
             "answer": "The tunnel opened in 1911 and is 426 metres long. Cars still pay a toll to use it."}, {"backed": {"type": "verify"}}),
]
for name, state, qs in tests:
    t0 = time.time()
    try:
        roles = {"context": "context", "answer": "answer"} if name == "verify" else None
        r = model.decide(state, qs, roles=roles)
        print(name, round(time.time()-t0,2), "s", json.dumps({k:v for k,v in r["answers"].items()}, ensure_ascii=False)[:500], flush=True)
    except Exception as e:
        print(name, "ERR", repr(e)[:400], flush=True)
