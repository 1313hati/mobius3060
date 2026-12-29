#!/usr/bin/env python3
"""MOBIUS-1 Flash INT4 baseline latency vs number of questions (shared read)."""
import json, statistics, sys, time, torch
from transformers import AutoModel
from pathlib import Path

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/mnt/ssd/llmlab/models/mobius-1-flash-int4"
OUT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash/data/bench_questions.json")

TEXT = (
    "Order 40-2217 was placed on 3 December by a customer in Hamburg for a grey desk lamp at 39 euros. "
    "It arrived on 9 December with a cracked shade. The customer needs it for a birthday on Saturday and asks "
    "for either an express replacement or a refund. The support agent has already confirmed the photo of the "
    "damage and the order number. The customer wrote: 'I want my money back today or a new lamp by Friday.' "
) * 12

def questions(n):
    qs = {}
    base = [
        ("Is the customer asking for a refund or replacement?", "noul", {}),
        ("Which team should answer?", "choice", {"criteria": {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}}),
        ("How upset is the customer?", "score", {"criteria": ["calm", "annoyed", "angry", "furious"]}),
    ]
    for i in range(n):
        text, kind, extra = base[i % len(base)]
        q = {"type": kind, "instructions": f"{text} (question {i})"}
        q.update(extra)
        if kind == "choice":
            q["criteria"] = {"returns": "Damaged or wrong goods", "billing": "Invoices and payments"}
        qs[f"q{i}"] = q
    return qs

def main():
    torch.cuda.empty_cache()
    t0 = time.time()
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, device_map="cuda", extensions=False)
    load_s = time.time() - t0
    mem = {"load_s": round(load_s, 2), "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
           "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
           "free_gib": round(torch.cuda.mem_get_info()[0] / 2**30, 2)}
    print("loaded", mem, flush=True)
    # warmup
    t0 = time.time(); model.decide(TEXT, questions(1)); print("warmup1", round(time.time()-t0, 3), flush=True)
    t0 = time.time(); model.decide(TEXT, questions(2)); print("warmup2", round(time.time()-t0, 3), flush=True)
    recs = []
    for n in (1, 8, 64, 128, 256):
        times = []
        last = None
        for _ in range(3):
            t0 = time.time()
            last = model.decide(TEXT, questions(n))
            times.append(time.time() - t0)
        rec = {"questions": n, "median_s": round(statistics.median(times), 3), "min_s": round(min(times), 3),
               "max_s": round(max(times), 3), "q_per_s": round(n / statistics.median(times), 2),
               "input_tokens": last["usage"]["input_tokens"], "answers": len(last["answers"])}
        recs.append(rec)
        print(rec, flush=True)
    out = {"model": MODEL, "memory": mem, "text_chars": len(TEXT),
           "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2), "runs": recs}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("saved", OUT)

if __name__ == "__main__":
    main()
