"""Train one label branch on cached taps of the labelled real set and score it on held-out real
images with pixel annotations. Writes RESULTS/decoders/<bb>_<res>/<cat>/<dec>_s<seed>.json."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .oom import retry_oom
from .cache import CachedSet, boxes_for, collate, splits
from .decoders import build
from .metrics import MaskStats
from .vaefeat import VAEHighRes, attach

N_VAL = 50   # --val: the last N_VAL labelled images are held out for design decisions (never the test set)

OPT = {  # optimiser of each method (DatasetDM: official config; FireDM: Mask2Former default)
    "road": ("adamw", 1e-4, 1e-2),
    "firedm": ("adamw", 1e-4, 5e-2),
    "datasetdm": ("adam", 1e-4, 1e-4),
}


def to_dev(batch, dev):
    out = {}
    for k, v in batch.items():
        if isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [t.to(dev, non_blocking=True) for t in v]
        elif torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def probs_for(model, loader, dev, res, vhr=None):
    model.eval()
    for batch in loader:
        b = attach(to_dev(batch, dev), vhr)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out = retry_oom(model, b, res)
        p = F.interpolate(model.predict(out).float(), size=(res, res), mode="bilinear", align_corners=False)
        yield batch["id"], p[:, 0].cpu().numpy(), batch["mask"][:, 0].numpy().astype(bool)


@torch.no_grad()
def evaluate(model, loader, dev, res, tau=0.5, vhr=None, cat=None):
    st = MaskStats()
    for ids, p, g in probs_for(model, loader, dev, res, vhr):
        for i in range(len(ids)):
            st.add(p[i] > tau, g[i], p[i], ids[i], boxes=boxes_for(cat, ids[i], res) if cat else None)
    return st


def latency_ms(model, sample, dev, res, n=20, vhr=None):
    """Per-image label-branch latency on cached taps, including the VAE-decoder map when used."""
    b0 = to_dev(collate([sample]), dev)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        for _ in range(3):
            model(attach(dict(b0), vhr), res)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            model(attach(dict(b0), vhr), res)
        if dev == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.time() - t0) / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", default="sd21b")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--cat", required=True)
    ap.add_argument("--dec", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--t", type=int, default=C.T_TAP)
    ap.add_argument("--n-label", type=int, default=C.N_LABEL)
    ap.add_argument("--n-test", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--p4", default="vae", choices=["vae", "up"], help="stride-4 map of the Road-Decoder")
    ap.add_argument("--val", action="store_true",
                    help=f"design run: train on the labelled set minus its last {N_VAL} images, score on those {N_VAL}")
    a = ap.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    sp = splits(a.cat)
    lab = sp["label"][:a.n_label]
    if a.val:
        tr = CachedSet(a.bb, a.res, a.cat, lab[:-N_VAL], a.t)
        te = CachedSet(a.bb, a.res, a.cat, lab[-N_VAL:], a.t)
    else:
        tr = CachedSet(a.bb, a.res, a.cat, lab, a.t)
        te = CachedSet(a.bb, a.res, a.cat, sp["test"][:a.n_test] if a.n_test else sp["test"], a.t)
    meta = tr.meta
    model = build(a.dec, meta["in_ch"], meta["strides"], meta["text_dim"], p4=a.p4).to(dev)
    vhr = VAEHighRes(a.bb, dev) if getattr(model, "needs_hr", False) else None
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tag = f"_{a.tag}" if a.tag else ""
    name = f"{a.dec}_s{a.seed}{tag}"
    out_dir = C.RESULTS / ("decoders_val" if a.val else "decoders") / f"{a.bb}_{a.res}" / a.cat
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir = C.ART / "decoders" / f"{a.bb}_{a.res}" / a.cat
    ck_dir.mkdir(parents=True, exist_ok=True)
    nw = int(os.environ.get("RDM_WORKERS", "2"))
    te_loader = torch.utils.data.DataLoader(te, batch_size=2, shuffle=False, num_workers=nw, collate_fn=collate)
    curve, t0 = [], time.time()
    tau = 0.5

    if a.dec == "diffumask":  # training-free: calibrate the threshold on the labelled set
        tr_loader = torch.utils.data.DataLoader(tr, batch_size=2, shuffle=False, num_workers=nw, collate_fn=collate)
        cand = np.linspace(0.05, 0.95, 19)
        tp = np.zeros_like(cand); fp = np.zeros_like(cand); fn = np.zeros_like(cand)
        for _, p, g in probs_for(model, tr_loader, dev, a.res, vhr):
            for j, c in enumerate(cand):
                pr = p > c
                tp[j] += (pr & g).sum(); fp[j] += (pr & ~g).sum(); fn[j] += (~pr & g).sum()
        tau = float(cand[int(np.argmax(tp / np.maximum(1, tp + fp + fn)))])
        model.tau.fill_(tau)
    else:
        fam = "road" if a.dec.startswith("road") else a.dec
        kind, lr, wd = OPT[fam]
        params = [p for p in model.parameters() if p.requires_grad]
        opt = (torch.optim.AdamW if kind == "adamw" else torch.optim.Adam)(params, lr=lr, weight_decay=wd)
        scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
        g = torch.Generator().manual_seed(a.seed)
        tr_loader = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, generator=g, drop_last=True,
                                                num_workers=nw, collate_fn=collate, persistent_workers=nw > 0)
        it, run = 0, []
        model.train()
        while it < a.iters:
            for batch in tr_loader:
                if it >= a.iters:
                    break
                def step(batch=batch):
                    opt.zero_grad(set_to_none=True)
                    b = attach(to_dev(batch, dev), vhr)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                        out = model(b, a.res)
                    loss, parts = model.loss(out, b["mask"])
                    scaler.scale(loss).backward()
                    return loss, parts
                loss, parts = retry_oom(step)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                it += 1
                run.append(float(loss))
                if it % 100 == 0 or it == 1:
                    curve.append({"iter": it, "loss": float(np.mean(run[-100:])), "sec": round(time.time() - t0, 1)})
                    print(json.dumps({"iter": it, **{k: round(v, 4) for k, v in parts.items()}, "loss": round(float(loss), 4),
                                      "sec": round(time.time() - t0, 1)}), flush=True)
    train_sec = time.time() - t0
    st = evaluate(model, te_loader, dev, a.res, tau, vhr, cat=a.cat)
    summ = st.summary()
    lat = latency_ms(model, te[0], dev, a.res, vhr=vhr)
    p4 = getattr(model, "p4", None)
    rec = {"bb": a.bb, "res": a.res, "cat": a.cat, "dec": a.dec, "seed": a.seed, "iters": a.iters if a.dec != "diffumask" else 0,
           "batch": a.batch, "t_tap": a.t, "n_label": len(tr), "n_test": len(te), "params_M": n_par / 1e6,
           "tau": tau, "train_sec": round(train_sec, 1), "decoder_ms": round(lat, 2), "metrics": summ, "curve": curve,
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "tag": a.tag, "p4": p4,
           "split": "val" if a.val else "test"}
    (out_dir / f"{name}.json").write_text(json.dumps(rec, indent=1))
    (out_dir / f"{name}_per_image.json").write_text(json.dumps(st.per_image()))
    if a.save and not a.val:
        torch.save({"state": model.state_dict(), "rec": {k: v for k, v in rec.items() if k != "curve"}}, ck_dir / f"{name}.pt")
    if a.seed == 0 and not a.val:  # qualitative pack: first six held-out images, image + GT + prediction
        qd = C.RESULTS / "qual_real" / f"{a.bb}_{a.res}" / a.cat
        (qd / name).mkdir(parents=True, exist_ok=True)
        sub = CachedSet(a.bb, a.res, a.cat, te.ids[:6], a.t)
        sl = torch.utils.data.DataLoader(sub, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate)
        from PIL import Image
        from .cache import load_pair
        with torch.no_grad():
            preds = [(ids, p) for ids, p, _ in probs_for(model, sl, dev, a.res, vhr)]
        for ids, p in preds:
            for i, sid in enumerate(ids):
                Image.fromarray(((p[i] > tau) * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(qd / name / f"{sid}.png")
                if not (qd / f"{sid}_img.jpg").exists():
                    img, gt = load_pair(a.cat, sid, 256)
                    Image.fromarray(img).save(qd / f"{sid}_img.jpg", quality=90)
                    Image.fromarray(gt * 255).save(qd / f"{sid}_gt.png")
    m = summ
    print(f"[result] {a.cat} {a.dec} s{a.seed}: IoU {m['iou']:.2f} Dice {m['dice']:.2f} BF {m['bf']:.2f} "
          f"params {n_par/1e6:.3f}M tau {tau} ({train_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
