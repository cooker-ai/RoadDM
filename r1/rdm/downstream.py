"""Downstream utility: train one fixed segmenter on a training set and test on real images.

Segmenter: U-Net with an ImageNet ResNet-34 encoder (segmentation_models_pytorch), input
768x768, AdamW (3e-4, wd 1e-4), cosine schedule with 100 warm-up steps, 2,000 iterations,
batch 8, BCE + Dice loss, flips / scale crops / photometric jitter. Identical for every
training set; only the images change. Metrics on the category's real test split (PA, F1,
AP, IoU of the anomaly class).
Training-set spec:  --real N  and/or  --syn SET:DEC:N  (repeatable).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config as C
from .oom import retry_oom
from .cache import boxes_for, load_pair, splits
from .metrics import MaskStats

RES = 768   # 2026-12-17 pilot (R300, three seeds): mean IoU over both categories 27.4 at 512^2, 30.3 at 768^2, ~25 at 1024^2


def seg_model():
    import segmentation_models_pytorch as smp
    from safetensors.torch import load_file
    m = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    w = C.MODELS / "smp_resnet34" / "model.safetensors"
    if w.exists():
        sd = load_file(str(w))
        sd = {k.replace("encoder.", "", 1) if k.startswith("encoder.") else k: v for k, v in sd.items()}
        own = m.encoder.state_dict()
        hit = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(hit)
        m.encoder.load_state_dict(own)
        print(f"[seg] ImageNet encoder weights: {len(hit)}/{len(own)} tensors loaded")
        assert len(hit) >= 0.95 * len([k for k in own if 'num_batches_tracked' not in k]), "encoder weights mismatch"
    else:
        print("[seg] WARNING: no ImageNet weights found")
    return m


class SegSet(torch.utils.data.Dataset):
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, items, train: bool, seed: int = 0):
        self.items, self.train = items, train
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def _load(self, it):
        if it[0] == "real":
            img, m = load_pair(it[1], it[2], RES)
        else:
            img = np.asarray(Image.open(it[1]).convert("RGB").resize((RES, RES), Image.BICUBIC))
            m = (np.asarray(Image.open(it[2]).convert("L").resize((RES, RES), Image.NEAREST)) > 127).astype(np.uint8)
        return img, m

    def __getitem__(self, i):
        img, m = self._load(self.items[i])
        img = img.astype(np.float32) / 255.0
        if self.train:
            r = self.rng
            if r.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
            s = r.uniform(0.6, 1.0)
            ch, cw = int(RES * s), int(RES * s)
            y0, x0 = r.randint(0, RES - ch), r.randint(0, RES - cw)
            img = np.asarray(Image.fromarray((img[y0:y0 + ch, x0:x0 + cw] * 255).astype(np.uint8)).resize((RES, RES), Image.BILINEAR)).astype(np.float32) / 255
            m = np.asarray(Image.fromarray(m[y0:y0 + ch, x0:x0 + cw]).resize((RES, RES), Image.NEAREST))
            img = np.clip((img - 0.5) * r.uniform(0.8, 1.2) + 0.5 + r.uniform(-0.1, 0.1), 0, 1)
        x = (img - self.MEAN) / self.STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float(), \
            torch.from_numpy(np.ascontiguousarray(m))[None].float()


def val_ids(cat):
    """Validation frames for protocol choices: frames of the training pool that are not in the label set, never the test
    split. RAOD frames are also kept only from videos without a label frame (video-disjoint); the unused TUMTraf frames
    come from the training sequences (the 300 label frames take most of the pool)."""
    sp = splits(cat)
    lab = set(sp["label"])
    cand = [s for s in sp["pool"] if s not in lab]
    if cat == "thrown":
        vids = {s.rsplit("_", 1)[0] for s in lab}
        cand = [s for s in cand if s.rsplit("_", 1)[0] not in vids]
    return sorted(cand)


def build_items(cat, real_n, syn_specs, seed, use_pool=False, nonempty=False):
    """Training items. With nonempty, generated pairs whose mask is empty are skipped (presence filter) and the first n
    pairs with a non-empty mask are used; if the set holds fewer, all of them are used and the shortfall is reported."""
    sp = splits(cat)
    src = sp["pool"] if use_pool else sp["label"]
    items = [("real", cat, s) for s in src[:real_n]] if real_n else []
    used = {}
    for spec in syn_specs:
        set_name, dec, n = spec.rsplit(":", 2)
        n = int(n)
        img_dir = C.ART / "gen" / set_name
        lab_dir = C.ART / "labels" / set_name / dec
        ids = sorted(int(p.stem) for p in lab_dir.glob("*.png"))
        if nonempty:
            ids = [i for i in ids if np.asarray(Image.open(lab_dir / f"{i}.png")).any()]
        elif len(ids) < n:
            raise SystemExit(f"{spec}: only {len(ids)} labelled images")
        items += [("syn", str(img_dir / f"{i}.jpg"), str(lab_dir / f"{i}.png")) for i in ids[:n]]
        used[spec] = min(n, len(ids))
    return items, used


def main(argv=None):
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", required=True)
    ap.add_argument("--real", type=int, default=0)
    ap.add_argument("--syn", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-test", type=int, default=0)
    ap.add_argument("--use-pool", action="store_true", help="real images from the whole training pool")
    ap.add_argument("--save-model", default="")
    ap.add_argument("--res", type=int, default=RES, help="training and test resolution (square)")
    ap.add_argument("--nonempty", action="store_true", help="presence filter: skip generated pairs with an empty mask")
    ap.add_argument("--subsample", type=int, default=0, help="keep a fixed random subset of this many generated pairs")
    ap.add_argument("--eval", choices=["test", "val"], default="test",
                    help="score on the test split, or on validation frames of the training pool (protocol pilots)")
    a = ap.parse_args(argv)
    RES = a.res
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    items, used = build_items(a.cat, a.real, a.syn, a.seed, a.use_pool, a.nonempty)
    if a.subsample:   # size-matched control: a fixed random subset of the generated pairs (same subset for every seed)
        syn_items = [it for it in items if it[0] == "syn"]
        keep = set(random.Random(12345).sample(range(len(syn_items)), min(a.subsample, len(syn_items))))
        items = [it for it in items if it[0] != "syn"] + [it for k, it in enumerate(syn_items) if k in keep]
    print(f"[downstream] training items: {len(items)} (real {a.real}, generated {used}, subsample {a.subsample})", flush=True)
    test_ids = splits(a.cat)["test"] if a.eval == "test" else val_ids(a.cat)
    print(f"[downstream] evaluation on {a.eval}: {len(test_ids)} images", flush=True)
    if a.n_test:
        test_ids = test_ids[:a.n_test]
    nw = int(os.environ.get("RDM_WORKERS", "3"))
    g = torch.Generator().manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(SegSet(items, True, a.seed), batch_size=a.batch, shuffle=True, generator=g,
                                     drop_last=len(items) >= a.batch, num_workers=nw, persistent_workers=nw > 0)
    model = seg_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.iters))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    it, t0, losses = 0, time.time(), []
    model.train()
    while it < a.iters:
        for x, m in dl:
            if it >= a.iters:
                break
            x, m = x.to(dev, non_blocking=True), m.to(dev, non_blocking=True)

            def step(x=x, m=m):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    lo = model(x)
                lo = lo.float()
                p = lo.sigmoid()
                dice = 1 - (2 * (p * m).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
                loss = F.binary_cross_entropy_with_logits(lo, m) + dice.mean()
                scaler.scale(loss).backward()
                return loss
            loss = retry_oom(step)
            scaler.step(opt)
            scaler.update()
            sched.step()
            it += 1
            losses.append(float(loss))
            if it % 200 == 0:
                print(json.dumps({"iter": it, "loss": round(float(np.mean(losses[-200:])), 4), "sec": round(time.time() - t0, 1)}), flush=True)
    train_sec = time.time() - t0
    if a.save_model:
        Path(a.save_model).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), a.save_model)
    model.eval()
    st = MaskStats()
    with torch.no_grad():
        for sid in test_ids:
            img, m = load_pair(a.cat, sid, RES)
            x = (img.astype(np.float32) / 255 - SegSet.MEAN) / SegSet.STD
            x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                p = retry_oom(model, x).float().sigmoid()[0, 0].cpu().numpy()
            st.add(p > 0.5, m.astype(bool), p, sid, boxes=boxes_for(a.cat, sid, RES))
    summ = st.summary()
    rec = {"cat": a.cat, "name": a.name, "seed": a.seed, "res": RES, "real": a.real, "syn": a.syn, "n_train": len(items),
           "nonempty": a.nonempty, "syn_used": used, "subsample": a.subsample, "eval": a.eval, "n_eval": len(test_ids),
           "iters": a.iters, "batch": a.batch, "train_sec": round(train_sec, 1), "metrics": summ,
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
    out = C.RESULTS / "downstream" / a.cat
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}_s{a.seed}.json").write_text(json.dumps(rec, indent=1))
    mm = summ
    print(f"[downstream] {a.cat} {a.name} s{a.seed}: PA {mm['pa']:.2f} F1 {mm['f1']:.2f} AP {mm.get('ap', 0):.2f} IoU {mm['iou']:.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
