"""Summarise the P4-source pilot (validation split of the labelled set) and apply the rule fixed
before the pilot ran: adopt 'vae' iff the mean paired difference (vae - up) of (IoU + BF)/2 over all
(category, decoder, seed) pairs is positive.

usage: python tools/p4_pilot.py <results dir> [categories...]   (default: thrown pedestrian)
"""
import json
import sys
from pathlib import Path

res = Path(sys.argv[1]) / "decoders_val" / "sd21b_512"
rows, diffs = [], []
for cat in (sys.argv[2:] or ["thrown", "pedestrian"]):
    for dec in ("road_base", "road_full"):
        for s in (0, 1):
            r = {}
            for p4 in ("vae", "up"):
                f = res / cat / f"{dec}_s{s}_val_p4{p4}.json"
                if f.exists():
                    m = json.loads(f.read_text())["metrics"]
                    r[p4] = (m["iou"], m["bf"], m["ap"])
            if len(r) == 2:
                d = ((r["vae"][0] - r["up"][0]) + (r["vae"][1] - r["up"][1])) / 2
                diffs.append(d)
            rows.append((cat, dec, s, r.get("vae"), r.get("up")))
fmt = lambda t: "   -   " if t is None else f"IoU {t[0]:5.2f} BF {t[1]:5.2f} AP {t[2]:5.2f}"
for cat, dec, s, v, u in rows:
    print(f"{cat:8s} {dec:10s} s{s} | vae {fmt(v)} | up {fmt(u)}")
if diffs:
    mean = sum(diffs) / len(diffs)
    print(f"pairs {len(diffs)}/8  mean (dIoU+dBF)/2 = {mean:+.2f}  ->  {'vae' if mean > 0 else 'up'}"
          + ("" if len(diffs) == 8 else "  (incomplete)"))
