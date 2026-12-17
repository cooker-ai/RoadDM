"""Label a generated set with a trained label branch (or the training-free baseline).

Each final latent is re-noised to t_tap and passed through the U-Net with the category tap
prompt (identical to training), the branch predicts the mask (threshold = its tau).
Masks -> ART/labels/<set>/<dec_name>/<i>.png ; stats -> RESULTS/labels/<set>__<dec>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config as C
from .cache import sid_seed
from .decoders import build
from .train_decoder import to_dev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="bb_res/cat/pvar")
    ap.add_argument("--dec-bb", default=None, help="backbone_res of the decoder (default: that of the set)")
    ap.add_argument("--dec", required=True, help="decoder file stem, e.g. road_full_s0")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args(argv)
    bbres, cat, pvar = a.set.split("/")
    bb_key, res = bbres.rsplit("_", 1)
    res = int(res)
    dec_dir = C.ART / "decoders" / (a.dec_bb or bbres) / cat
    ck = torch.load(dec_dir / f"{a.dec}.pt", map_location="cpu")
    meta = json.loads((C.CACHE / f"{bbres}_t{C.T_TAP}" / cat / "meta.json").read_text())
    text = torch.load(C.CACHE / f"{bbres}_t{C.T_TAP}" / cat / "text.pt")
    dec_name = a.dec.rsplit("_s", 1)[0]
    p4 = ck["rec"].get("p4") or "up"          # checkpoints written before the P4 option used 'up'
    model = build(dec_name, meta["in_ch"], meta["strides"], meta["text_dim"], p4=p4)
    model.load_state_dict(ck["state"])
    tau = float(ck["rec"].get("tau", 0.5))
    from .backbones import Backbone
    from .vaefeat import VAEHighRes, attach
    bb = Backbone(bb_key)
    dev = bb.exec_device
    model.to(dev).eval()
    vhr = VAEHighRes(bb_key, dev) if getattr(model, "needs_hr", False) else None
    src = C.ART / "gen" / a.set
    out = C.ART / "labels" / a.set / a.dec
    out.mkdir(parents=True, exist_ok=True)
    ck_path = dec_dir / f"{a.dec}.pt"
    gen_fp = src / "_prompts.json"
    fp = {"size": ck_path.stat().st_size, "mtime": int(ck_path.stat().st_mtime), "p4": p4,
          "gen": gen_fp.read_text() if gen_fp.exists() else None,
          "gen_mtime": int((src / "meta.jsonl").stat().st_mtime) if (src / "meta.jsonl").exists() else None}
    fp_f = out / "_ckpt.json"
    old = json.loads(fp_f.read_text()) if fp_f.exists() else None
    if old != fp:   # decoder (re)trained or provenance unknown: masks already on disk are stale
        stale = list(out.glob("*.png"))
        for f in stale:
            f.unlink()
        if stale:
            print(f"[label] decoder checkpoint changed; removed {len(stale)} stale masks", flush=True)
    fp_f.write_text(json.dumps(fp))
    ids = sorted(int(p.stem.split(".")[0]) for p in src.glob("*.lat.pt"))
    if a.n:
        ids = ids[:a.n]
    prompt, phrase = C.CATEGORIES[cat]["tap_prompt"], C.CATEGORIES[cat]["phrase"]
    tok_mask = torch.zeros(1, 77)
    tok_mask[0, text["tok"]] = 1
    fg, empty, t0 = [], 0, time.time()
    for i in ids:
        dst = out / f"{i}.png"
        if dst.exists():
            m = np.asarray(Image.open(dst)) > 127
            fg.append(float(m.mean())); empty += int(not m.any())
            continue
        z0 = torch.load(src / f"{i}.lat.pt").float()[None]
        tap = bb.tap(z0, [prompt], phrase, [sid_seed(f"{a.set}/{i}")], C.T_TAP, keep_all=True)
        batch = {k: tap[k] for k in ("feats", "attn_p", "attn_all")}
        batch["text"] = text["text"][None].to(dev)
        batch["tok_mask"] = tok_mask.to(dev)
        batch["z0"] = z0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(dev).type == "cuda"):
            o = model(attach(to_dev(batch, dev), vhr), res)
        p = F.interpolate(model.predict(o).float(), size=(res, res), mode="bilinear", align_corners=False)[0, 0]
        m = (p > tau).cpu().numpy()
        Image.fromarray(m.astype(np.uint8) * 255).save(dst)
        fg.append(float(m.mean())); empty += int(not m.any())
    fg = np.array(fg)
    rec = {"set": a.set, "dec": a.dec, "n": len(ids), "tau": tau, "fg_mean": float(fg.mean()), "fg_median": float(np.median(fg)),
           "empty_rate": empty / max(1, len(ids)), "sec": round(time.time() - t0, 1)}
    dstj = C.RESULTS / "labels" / f"{a.set.replace('/', '__')}__{a.dec}.json"
    dstj.parent.mkdir(parents=True, exist_ok=True)
    dstj.write_text(json.dumps(rec, indent=1))
    print(f"[label] {rec}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
