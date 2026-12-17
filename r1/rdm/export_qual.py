"""Export a small qualitative pack (images + masks) of a generated set into the pushed results.

RESULTS/qual/<set>/<dec>/<i>_img.jpg (512 px, q90) and <i>_mask.png for the first K images,
plus real test examples with GT and predictions of each label branch when requested.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from PIL import Image

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--decs", nargs="+", default=["road_full_s0"])
    ap.add_argument("--k", type=int, default=12)
    a = ap.parse_args(argv)
    src = C.ART / "gen" / a.set
    out = C.RESULTS / "qual" / a.set
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    mfile = src / "meta.jsonl"
    for line in (mfile.read_text(encoding="utf-8").splitlines() if mfile.exists() else []):
        if line.strip():
            r = json.loads(line)
            meta[r["i"]] = r
    # the first k images of the set by index, taken from the image files themselves (a lost meta line must not shift
    # the exported indices, which the figures pair across sets generated from the same prompts and seeds)
    ids = sorted(int(p.stem) for p in src.glob("*.jpg") if p.stem.isdigit())[:a.k]
    for i in ids:
        Image.open(src / f"{i}.jpg").convert("RGB").resize((512, 512), Image.BICUBIC).save(out / f"{i}_img.jpg", quality=90)
        for d in a.decs:
            mp = C.ART / "labels" / a.set / d / f"{i}.png"
            if mp.exists():
                (out / d).mkdir(exist_ok=True)
                Image.open(mp).convert("L").resize((512, 512), Image.NEAREST).save(out / d / f"{i}_mask.png")
    (out / "prompts.json").write_text(json.dumps({i: meta.get(i, {"i": i, "meta": "missing"}) for i in ids}, indent=1,
                                                 ensure_ascii=False))
    print(f"[qual] {a.set}: {len(ids)} images")


if __name__ == "__main__":
    main(sys.argv[1:])
