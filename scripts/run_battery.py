#!/usr/bin/env python3
"""Run the code+agentic decision battery, score it, optional optimisations (triton + compiled non-linear)."""
import argparse, json, statistics, sys, time, torch
from pathlib import Path
from transformers import AutoModel

ROOT = Path("/home/hati/code/llmlab/research-log/mobius-1-flash")
sys.path.insert(0, str(ROOT / "scripts"))
from triton_int4_v2 import int4_mm2

MODEL_TEXT = "/mnt/ssd/llmlab/models/mobius-1-flash-int4-textonly"
EXTS = ["verify", "extract", "span", "relation"]

def norm(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return str(v).rstrip("0").rstrip(".") if isinstance(v, float) and v.is_integer() else str(v)
    s = str(v).strip().strip('"').strip("'")
    try:
        if s.endswith(".0") and s[:-2].lstrip("-").isdigit(): s = s[:-2]
    except Exception: pass
    return s.lower()

def score(exp, ans, qtype):
    """Return (got, correct, confidence)."""
    if "error" in ans: return {"error": ans["error"]}, False, 0.0
    if qtype == "noul":
        p = float(ans["noul"]); return round(p, 4), (p >= 0.5) == bool(exp), (p if exp else 1 - p)
    if qtype == "choice":
        got = ans.get("choice"); conf = float(ans.get("confidence", 0.0))
        return got, got == exp, conf
    if qtype == "score":
        s = float(ans.get("score", 0)); got = int(round(s))
        conf = float(ans.get("confidence", 0.0)); return round(s, 3), got == exp, conf
    if qtype == "verify":
        # noul is probability the answer is supported
        p = float(ans["noul"]); return round(p, 4), (p >= 0.5) == bool(exp), (p if exp else 1 - p)
    if qtype == "extract":
        got = ans.get("value"); conf = float(ans.get("found") or 0.0)
        return got, norm(got) == norm(exp), conf
    raise ValueError(qtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/battery_opt.json"))
    ap.add_argument("--baseline", action="store_true", help="no triton/compile patches")
    ap.add_argument("--compile-nonlinear", action="store_true", help="also torch.compile attend/delta_rule/scaled/unit")
    args = ap.parse_args()
    torch.cuda.empty_cache()
    t_load = time.time()
    model = AutoModel.from_pretrained(MODEL_TEXT, trust_remote_code=True, device_map="cuda", extensions=EXTS)
    load_s = time.time() - t_load
    if not args.baseline:
        qmod = sys.modules[[m for m in sys.modules if m.endswith("mobius_quant")][0]]
        qmod.Int4.product = lambda self, x, _=None: int4_mm2(
            x, self.weight_packed, self.weight_scale, self.out, self.group,
            block_n=128, block_k=64, num_warps=8)
        if args.compile_nonlinear:
            nm = sys.modules[[m for m in sys.modules if m.endswith("mobius_network")][0]]
            for name in ("attend", "delta_rule", "scaled", "unit"):
                setattr(nm, name, torch.compile(getattr(nm, name), dynamic=True))
    scenarios = json.loads(ROOT.joinpath("data/decision_battery.json").read_text())["scenarios"]
    rows = []; t_all = time.time()
    for s in scenarios:
        t0 = time.time()
        try:
            r = model.decide(s["state"], s["questions"], roles=s.get("roles"))
            dt = time.time() - t0
            for qname, exp in s["expected"].items():
                q = s["questions"][qname]
                ans = r["answers"].get(qname, {"error": "missing"})
                got, ok, conf = score(exp, ans, q["type"])
                rows.append({"id": s["id"], "group": s["group"], "q": qname, "type": q["type"], "expected": exp,
                             "got": got, "correct": ok, "confidence": round(conf, 4),
                             "scenario_s": round(dt, 2), "usage": r.get("usage"), "raw": ans})
            extra = {k: v for k, v in r.items() if k not in ("answers", "usage")}
            if extra:
                rows[-1]["extra_keys"] = list(extra.keys()); rows[-1]["extra"] = extra
        except Exception as e:
            dt = time.time() - t0
            for qname, exp in s["expected"].items():
                rows.append({"id": s["id"], "group": s["group"], "q": qname, "type": s["questions"][qname]["type"],
                             "expected": exp, "got": None, "correct": False, "confidence": 0.0,
                             "scenario_s": round(dt, 2), "error": repr(e)[:500]})
        print(s["id"], round(dt, 2), "s", [int(r["correct"]) for r in rows if r["id"] == s["id"]], flush=True)
    total_s = time.time() - t_all
    def summary(rs):
        n = len(rs); c = sum(x["correct"] for x in rs)
        conf_c = [x["confidence"] for x in rs if x["correct"]]; conf_w = [x["confidence"] for x in rs if not x["correct"]]
        return {"n": n, "correct": c, "accuracy": round(c / n, 4) if n else 0,
                "mean_conf_correct": round(statistics.mean(conf_c), 4) if conf_c else None,
                "mean_conf_wrong": round(statistics.mean(conf_w), 4) if conf_w else None}
    summ = {"all": summary(rows),
            "by_group": {g: summary([x for x in rows if x["group"] == g]) for g in ("code", "agentic")},
            "by_type": {t: summary([x for x in rows if x["type"] == t]) for t in sorted(set(x["type"] for x in rows))}}
    out = {"model": MODEL_TEXT, "mode": "baseline" if args.baseline else "opt", "load_s": round(load_s, 2),
           "battery_s": round(total_s, 2), "summary": summ, "rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1))
    print("saved", args.out)

if __name__ == "__main__":
    main()
