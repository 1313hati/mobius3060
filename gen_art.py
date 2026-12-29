#!/usr/bin/env python3
"""Generate 3D black/white + orange-glimpse MONO FUTURIST art for the MOBIUS-1 Flash article."""
import subprocess, sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "photos"; PHOTOS.mkdir(exist_ok=True)
MAKE = Path.home() / "image-studio" / "make_qwen.py"

ACCENT = (", black and white monochrome base with exactly one small vivid orange (#FF5A1F) accent: "
          "a single glowing orange edge or one small orange geometric solid, everything else pure black, white and silver")
BASE = (", high-end 3D render, sculptural three-dimensional geometric and mathematical forms, glossy black obsidian "
        "and matte white ceramic volumes, brushed steel, dramatic soft studio lighting, shallow depth of field, "
        "soft out-of-focus blur, faint dot matrix grid in the dark background, pure black background, generous "
        "negative space, very few elements, minimal, futuristic, high contrast, clean, no text, no letters, "
        "no numbers, no watermark, no people")
LEFT = ", all forms concentrated on the right half of the frame, the left half left as clean empty black"

SPECS = [
    ("hero_mobius", 6301,
     "a three-dimensional Möbius-like loop built from three groups of four thick matte white ceramic slabs and dark glass blocks, orbiting a small brushed-steel core cube, one thin glowing orange segment along one loop edge and one tiny orange cube floating beside the core" + LEFT + ACCENT + BASE),
    ("one_read", 6302,
     "a large faceted white ceramic lens-prism on the right reading a long thin horizontal chain of tiny white cubes, dozens of fine white rays fanning out to small white spheres, one single ray glowing orange" + LEFT + ACCENT + BASE),
    ("int4_kernel", 6303,
     "a dense three-dimensional lattice of tiny glossy black cubes packed inside a floating translucent glass block, a narrow glowing orange geometric wedge passing through the packed lattice, stacked white ceramic plates behind it" + LEFT + ACCENT + BASE),
    ("context_ladder", 6304,
     "a three-dimensional staircase of six tall black glass slabs rising from left to right, the top slab edge glowing orange, one white ceramic sphere hovering above the steps, thin white hairline rails" + LEFT + ACCENT + BASE),
    ("speed", 6305,
     "a black obsidian torus pierced by a thin orange arrow-like needle, brushed steel spheres and slender white motion lines trailing behind, minimal 3D vector sculpture" + LEFT + ACCENT + BASE),
    ("battery", 6306,
     "a three-dimensional grid of black and white ceramic cubes and prisms like a sparse chessboard, one single small orange cube glowing in the middle of the grid, soft reflections" + LEFT + ACCENT + BASE),
    ("extensions", 6307,
     "a white ceramic core sphere with six slender articulated rectangular arms and faceted lens-prisms extending outward, one arm glowing orange, dark glass brackets" + LEFT + ACCENT + BASE),
    ("limits", 6308,
     "a three-dimensional wall of stacked white and black cubes with a narrow vertical glowing orange gap and one orange cube sliding out of the gap, deep shadow and soft blur" + LEFT + ACCENT + BASE),
]

def main():
    only = set(sys.argv[1:])
    for name, seed, prompt in SPECS:
        if only and name not in only: continue
        dest = PHOTOS / f"{name}.jpg"
        if dest.exists():
            print("skip", dest.name, flush=True); continue
        cmd = [sys.executable, str(MAKE), prompt, "--width", "1568", "--turbo", "--seed", str(seed)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL", name, r.stderr[-600:], flush=True); continue
        out = None
        for line in r.stdout.splitlines():
            if line.startswith("/") and "qwen21_" in line:
                out = Path(line.split()[0])
        if not out or not out.is_file():
            print("NO OUTPUT", name, r.stdout[-400:], r.stderr[-400:], flush=True); continue
        Image.open(out).convert("RGB").save(dest, quality=93)
        print("ok", dest.name, r.stdout.strip().splitlines()[-1], flush=True)

if __name__ == "__main__":
    main()
