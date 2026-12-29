#!/usr/bin/env python3
"""Turn research-log/mobius-1-flash/article.md into ordered blocks for the X Articles editor."""
import json, re
from pathlib import Path

BASE = Path("/home/hati/code/llmlab/research-log/mobius-1-flash")
SRC = BASE / "article.md"
OUT = BASE / "article_blocks.json"
IMAGES = ["02-one-read", "03-int4-kernel", "04-speed", "05-context", "06-battery", "07-extensions", "08-limits"]

lines = SRC.read_text(encoding="utf-8").splitlines()
blocks = []
i = 0
img_i = 0
table_buf = []

def flush_table():
    global table_buf
    if not table_buf:
        return
    rows = [r for r in table_buf if not re.match(r"^\|[-:| ]+\|$", r.strip())]
    if rows:
        head = [c.strip() for c in rows[0].strip().strip("|").split("|")]
        for r in rows[1:]:
            cells = [c.strip().replace("**", "") for c in r.strip().strip("|").split("|")]
            left = cells[0]
            pairs = ", ".join(f"{h} {v}" for h, v in zip(head[1:], cells[1:]) if v)
            blocks.append({"type": "li", "text": f"{left} — {pairs}"})
    table_buf = []

while i < len(lines):
    line = lines[i].rstrip()
    if line.strip().startswith("```"):
        flush_table(); i += 1; code = []
        while i < len(lines) and not lines[i].strip().startswith("```"):
            code.append(lines[i].rstrip()); i += 1
        i += 1
        blocks.append({"type": "code", "text": "\n".join(code)})
        continue
    if line.startswith("|"):
        table_buf.append(line); i += 1; continue
    flush_table()
    if not line.strip():
        i += 1; continue
    m = re.match(r"^\[image (\d+): (.+)\]$", line.strip())
    if m:
        n = int(m.group(1))
        if n != 1:
            blocks.append({"type": "img", "file": IMAGES[img_i], "caption": m.group(2)})
            img_i += 1
        i += 1; continue
    if line.startswith("# "):
        i += 1; continue
    if line.startswith("## "):
        blocks.append({"type": "h2", "text": line[3:].strip()})
    elif line.startswith("### "):
        blocks.append({"type": "h3", "text": line[4:].strip()})
    elif line.startswith("- "):
        blocks.append({"type": "li", "text": line[2:].strip()})
    elif line.startswith("*") and line.endswith("*") and not line.startswith("**"):
        blocks.append({"type": "p", "text": line.strip("*"), "italic": True})
    else:
        blocks.append({"type": "p", "text": line.strip()})
    i += 1
flush_table()

for b in blocks:
    if b["type"] == "img":
        b["caption"] = b.get("caption", "")
OUT.write_text(json.dumps({"blocks": blocks}, indent=1, ensure_ascii=False) + "\n")
imgs = sum(1 for b in blocks if b["type"] == "img")
words = sum(len(b["text"].split()) for b in blocks if b["type"] != "img")
print("blocks", len(blocks), "images", imgs, "words", words, "img order", IMAGES[:img_i])
