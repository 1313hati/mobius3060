#!/usr/bin/env python3
"""MOBIUS INT4 context-length curve: 2K..64K token state, fact retrieval, VRAM, latency (Triton optimised)."""
import json, statistics, sys, time, torch
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
sys.path.insert(0, "/home/hati/code/llmlab/research-log/mobius-1-flash/scripts")
from triton_int4_v2 import int4_mm2
from mobius_opt import patch_sdpa_chunked, patch_chunked_attention

ROOT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash")
MODEL = "/mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly"
OUT = ROOT / "data/context_core_chunked.json"

FILLER = [
 "The regional logistics team reviews warehouse throughput every Monday morning and records the number of pallets moved, the average dock wait time, and any open safety observations.",
 "Suppliers submit delivery notices through the portal at least one day before arrival, and the receiving desk checks the purchase order, the packing list, and the condition of each carton.",
 "During the quarterly training session, staff practise scanning incoming shipments, labelling mixed pallets, and escalating damaged goods to the returns desk before the end of the shift.",
 "The operations bulletin reminds drivers that the north gate closes at 22:00, that electric forklifts charge in bay three, and that visitor badges must be returned at reception.",
 "A routine audit samples ten receipts per week, compares the recorded quantities against the warehouse management system, and files any mismatch with the inventory controller.",
]
FACTS = [
 (0.15, "The Berlin warehouse clearance code is ORBIT-7731."),
 (0.40, "The maintenance window starts on Thursday at 03:40 UTC."),
 (0.65, "The database failover owner is Mira Kowalski."),
 (0.90, "The audit log retention period is 45 days."),
]
Q = {
 "code": {"type": "choice", "instructions": "Which clearance code belongs to the Berlin warehouse?",
          "criteria": {"ORBIT-7731": "The Berlin warehouse clearance code", "ORBIT-7732": "Another warehouse code",
                       "ORBIT-7713": "Another warehouse code", "none": "No clearance code is stated"}},
 "owner": {"type": "noul", "instructions": "Is the database failover owner named Mira Kowalski?"},
 "maintenance": {"type": "noul", "instructions": "Does the maintenance window start on Thursday at 03:40 UTC?"},
 "retention": {"type": "noul", "instructions": "Is the audit log retention period 45 days?"},
 "wrong_code": {"type": "noul", "instructions": "Is the Berlin warehouse clearance code ORBIT-7732?"},
}
EXP = {"code": "ORBIT-7731", "owner": True, "maintenance": True, "retention": True, "wrong_code": False}

def build_text(tokenizer, target_tokens):
    fill_ids = tokenizer.encode(" ".join(FILLER) + " ", add_special_tokens=False)
    fact_ids = [(pos, tokenizer.encode(s + " ", add_special_tokens=False)) for pos, s in FACTS]
    n_facts = sum(len(ids) for _, ids in fact_ids)
    total_fill = max(0, target_tokens - n_facts)
    # sequence of filler tokens with facts inserted at target fractions
    out = []
    fact_at = sorted((int(p * total_fill), ids) for p, ids in fact_ids)
    fi = 0
    pos = 0
    while pos < total_fill:
        while fi < len(fact_at) and pos >= fact_at[fi][0]:
            out.extend(fact_at[fi][1]); fi += 1
        out.append(fill_ids[pos % len(fill_ids)]); pos += 1
    while fi < len(fact_at):
        out.extend(fact_at[fi][1]); fi += 1
    text = tokenizer.decode(out)
    return text, len(tokenizer.encode(text, add_special_tokens=False))

def main():
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    t0 = time.time()
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, device_map="cuda", extensions=False)
    load_s = time.time() - t0
    qmod = sys.modules[[m for m in sys.modules if m.endswith("mobius_quant")][0]]
    qmod.Int4.product = lambda self, x, _=None: int4_mm2(x, self.weight_packed, self.weight_scale, self.out, self.group,
                                                         block_n=128, block_k=64, num_warps=8)
    patch_sdpa_chunked(budget_mb=256)
    patch_chunked_attention(chunk=4096)
    print("loaded", round(load_s, 2), "s; chunked attention on", flush=True)
    recs = []
    for target in (2000, 8000, 16000, 32000, 64000):
        text, ntok = build_text(tokenizer, target)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            r = model.decide(text, Q)
            dt = time.time() - t0
            got = {k: r["answers"][k].get("choice") if Q[k]["type"] == "choice" else r["answers"][k].get("noul") for k in Q}
            ok = {}
            for k in Q:
                if Q[k]["type"] == "choice": ok[k] = got[k] == EXP[k]
                else: ok[k] = (got[k] >= 0.5) == EXP[k]
            rec = {"target_tokens": target, "state_tokens": ntok, "wall_s": round(dt, 2), "tok_per_s": round(ntok / dt, 1),
                   "accuracy": sum(ok.values()) / len(ok), "facts_ok": ok, "raw": got,
                   "usage": r.get("usage"),
                   "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                   "free_after_gib": round(torch.cuda.mem_get_info()[0] / 2**30, 2)}
            print(rec, flush=True)
        except Exception as e:
            dt = time.time() - t0
            rec = {"target_tokens": target, "state_tokens": ntok, "error": repr(e)[:500], "wall_s": round(dt, 2)}
            print("ERR", rec, flush=True)
        recs.append(rec)
    # ceiling test: state near 65,500 tokens + a question should be rejected by the request check
    text, ntok = build_text(tokenizer, 65500)
    try:
        r = model.decide(text, {"x": {"type": "noul", "instructions": "Is the clearance code ORBIT-7731?"}})
        ceil = {"state_tokens": ntok, "result": "accepted", "usage": r.get("usage")}
    except Exception as e:
        ceil = {"state_tokens": ntok, "result": "rejected", "error": repr(e)[:300]}
    print("ceiling", ceil, flush=True)
    out = {"model": MODEL, "load_s": round(load_s, 2), "runs": recs, "ceiling": ceil,
           "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("saved", OUT)

if __name__ == "__main__":
    main()
