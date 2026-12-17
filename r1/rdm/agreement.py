"""E6 complement: agreement of RoadDM masks on generated images with an independent reference.

The reference is a segmenter trained only on the human-annotated real training pool of the
category (all pool images, same recipe as the downstream model) and checked on the real test
split. On every generated image of the 512 set it predicts a mask independently of the
diffusion features; agreement with the RoadDM label branch is reported as IoU / Dice / BF.
This is a model-based reference, not a human annotation of the generated images.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config as C
from . import downstream as D
from .cache import splits
from .metrics import MaskStats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", required=True)
    ap.add_argument("--set", default=None)
    ap.add_argument("--dec", default="road_full_s0")
    ap.add_argument("--iters", type=int, default=3000)
    a = ap.parse_args(argv)
    setn = a.set or f"sd21b_512/{a.cat}/full"
    pool = splits(a.cat)["pool"]
    name = f"REF_pool{len(pool)}"
    ck = C.ART / "reference" / f"{a.cat}_{name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not ck.exists():
        D.main(["--cat", a.cat, "--real", str(len(pool)), "--name", name, "--seed", "0", "--iters", str(a.iters),
                "--save-model", str(ck), "--use-pool"])
    model = D.seg_model().to(dev).eval()
    model.load_state_dict(torch.load(ck, map_location=dev))
    gen = C.ART / "gen" / setn
    lab = C.ART / "labels" / setn / a.dec
    st = MaskStats()
    ref_fg = []
    with torch.no_grad():
        for p in sorted(lab.glob("*.png"), key=lambda q: int(q.stem)):
            img = np.asarray(Image.open(gen / f"{p.stem}.jpg").convert("RGB").resize((D.RES, D.RES), Image.BICUBIC))
            x = (img.astype(np.float32) / 255 - D.SegSet.MEAN) / D.SegSet.STD
            x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                r = model(x).float().sigmoid()[0, 0].cpu().numpy() > 0.5
            m = np.asarray(Image.open(p).convert("L").resize((D.RES, D.RES), Image.NEAREST)) > 127
            st.add(m, r, None, p.stem)          # RoadDM mask scored against the reference
            ref_fg.append(float(r.mean()))
    ref_test = json.loads((C.RESULTS / "downstream" / a.cat / f"{name}_s0.json").read_text())["metrics"]
    rec = {"cat": a.cat, "set": setn, "dec": a.dec, "reference": name, "reference_test_metrics": ref_test,
           "agreement": st.summary(), "ref_fg_mean": float(np.mean(ref_fg)), "ref_empty_rate": float(np.mean(np.array(ref_fg) == 0))}
    out = C.RESULTS / "agreement" / f"{a.cat}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    g = rec["agreement"]
    print(f"[agree] {a.cat}: IoU {g['iou']:.2f} Dice {g['dice']:.2f} BF {g['bf']:.2f} (ref test IoU {ref_test['iou']:.2f})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
