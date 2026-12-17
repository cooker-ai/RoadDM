"""Nearest-neighbour references for the memorisation check of the domain adapter (tab:adapter).

The NN statistic of fidelity.py compares every generated image with its nearest label frame. Label frames come from
fixed highway cameras, so a high similarity can mean that an image shows the same camera view, not that it copies a
frame. This job adds two real-frame references and a visual check, per category:

* test : held-out test frames (other videos or sequences) against the label frames;
* pool : frames of the training pool outside the label set (the same camera network, partly the same videos or
         sequences) against the label frames;
* sets : for each routed generated set, with and without the domain adapter, the nearest label frame of every image,
         the number of distinct label frames among the near duplicates (> 0.95), and a contact sheet of the most
         similar pairs (generated image | nearest label frame) for inspection.

usage: python -m rdm.nnref --cat pedestrian
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from . import config as C
from .cache import load_pair, splits
from .fidelity import clip_feats, nn_sim

SETS = ("sd21b_512", "sd21v_768", "sdxl_1024")
DUP = 0.95


def _frames(cat, ids, res):
    return [Image.fromarray(load_pair(cat, s, res)[0]) for s in ids]


def _sheet(pairs, size=224):
    """Rows of (generated image, nearest label frame, similarity)."""
    sheet = Image.new("RGB", (2 * size + 6, len(pairs) * (size + 6)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (g, r, s) in enumerate(pairs):
        y = i * (size + 6)
        sheet.paste(g.convert("RGB").resize((size, size)), (0, y))
        sheet.paste(r.convert("RGB").resize((size, size)), (size + 6, y))
        d.rectangle([0, y, 70, y + 16], fill="black")
        d.text((3, y + 2), f"cos {s:.3f}", fill="white")
    return sheet


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args(argv)
    cat, res = a.cat, a.res
    sp = splits(cat)
    lab = list(sp["label"])
    labset = set(lab)
    extra = [s for s in sp.get("pool", []) if s not in labset][:300]
    lab_im = _frames(cat, lab, res)
    f_lab = clip_feats(lab_im)[0]
    m_test = nn_sim(clip_feats(_frames(cat, sp["test"], res))[0], f_lab)
    m_pool = nn_sim(clip_feats(_frames(cat, extra, res))[0], f_lab)
    rec = {"cat": cat, "res": res, "n_label": len(lab), "n_test": len(sp["test"]), "n_pool": len(extra),
           "nn_test_mean": float(m_test.mean()), "nn_test_dup95": float((m_test > DUP).mean()),
           "nn_pool_mean": float(m_pool.mean()), "nn_pool_dup95": float((m_pool > DUP).mean()), "sets": {}}
    out = C.RESULTS / "nnref"
    out.mkdir(parents=True, exist_ok=True)
    for c in SETS:
        for tag in ("full", "full_noad"):
            gen = C.ART / "gen" / c / cat / tag
            imgs = sorted(gen.glob("*.jpg"), key=lambda p: int(p.stem)) if gen.is_dir() else []
            if not imgs:
                continue
            sim = clip_feats([str(p) for p in imgs])[0] @ f_lab.T
            j, m = sim.argmax(1), sim.max(1)
            dup = m > DUP
            order = np.argsort(-m)[:a.top]
            rec["sets"][f"{c}/{tag}"] = {
                "n": len(imgs), "nn_mean": float(m.mean()), "dup95": float(dup.mean()),
                "dup_distinct_label_frames": int(len(set(j[dup].tolist()))),
                "top": [{"image": imgs[i].name, "label": lab[j[i]], "cos": float(m[i])} for i in order]}
            _sheet([(Image.open(imgs[i]), lab_im[j[i]], float(m[i])) for i in order]).save(
                out / f"{cat}__{c}__{tag}.jpg", quality=85)
            print(f"[nnref] {cat} {c}/{tag}: nn {m.mean():.3f}, dup {dup.mean():.3f}, "
                  f"{rec['sets'][f'{c}/{tag}']['dup_distinct_label_frames']} distinct label frames", flush=True)
    (out / f"{cat}.json").write_text(json.dumps(rec, indent=1))
    print(f"[nnref] {cat}: test {rec['nn_test_mean']:.3f}/{rec['nn_test_dup95']:.3f}, "
          f"pool {rec['nn_pool_mean']:.3f}/{rec['nn_pool_dup95']:.3f}", flush=True)


if __name__ == "__main__":
    main()
