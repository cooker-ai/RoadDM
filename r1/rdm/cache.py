"""Tapped-feature cache: one file per (backbone, resolution, t_tap, category, sample).

Real images are resized to RxR (bilinear; masks nearest), VAE-encoded (posterior mean),
re-noised to t_tap with a per-sample seed and passed once through the frozen U-Net with the
category tap prompt. The cache is what every label branch trains and is evaluated on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config as C


def sid_seed(sid: str) -> int:
    return C.TAP_SEED + int(hashlib.md5(sid.encode()).hexdigest()[:8], 16) % 1_000_000


def load_pair(cat: str, sid: str, res: int):
    d = C.PREP / cat
    img = Image.open(d / "images" / f"{sid}.jpg").convert("RGB").resize((res, res), Image.BICUBIC)
    m = Image.open(d / "masks" / f"{sid}.png").convert("L").resize((res, res), Image.NEAREST)
    return np.asarray(img), (np.asarray(m) > 127).astype(np.uint8)


def splits(cat: str) -> dict:
    return json.loads((C.PREP / cat / "splits.json").read_text())


_BOXES = {}


def boxes_for(cat: str, sid: str, res: int):
    """Human boxes of a prepared image scaled to res x res ([x1, y1, x2, y2]); None if the category has none."""
    if cat not in _BOXES:
        f = C.PREP / cat / "boxes.json"
        _BOXES[cat] = json.loads(f.read_text()) if f.exists() else None
    bx = _BOXES[cat]
    if bx is None or sid not in bx:
        return None
    side = Image.open(C.PREP / cat / "masks" / f"{sid}.png").size[0]
    s = res / side
    return [[v * s for v in b] for b in bx[sid]]


def cache_dir(bb: str, res: int, cat: str, t_tap: int = C.T_TAP) -> Path:
    return C.CACHE / f"{bb}_{res}_t{t_tap}" / cat


def build(bb_key: str, res: int, cat: str, which=("label", "test"), t_tap: int = C.T_TAP, batch: int = 4,
          backbone=None, limit: int = 0):
    from .backbones import Backbone
    out = cache_dir(bb_key, res, cat, t_tap)
    out.mkdir(parents=True, exist_ok=True)
    sp = splits(cat)
    ids = []
    for w in which:
        ids += [i for i in (sp[w][:limit] if limit else sp[w]) if i not in ids]
    todo = [i for i in ids if not (out / f"{i}.pt").exists()]
    todo_z = [i for i in ids if i not in todo and not (out / f"{i}.z0.pt").exists()]
    meta_f = out / "meta.json"
    if not todo and not todo_z and meta_f.exists():
        print(f"[cache] {out} complete ({len(ids)})")
        return out
    bb = backbone or Backbone(bb_key)
    cat_cfg = C.CATEGORIES[cat]
    prompt = cat_cfg["tap_prompt"]

    def latents(chunk):
        imgs = [load_pair(cat, s, res)[0] for s in chunk]
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1
        return bb.encode_images(x)

    for k in range(0, len(todo_z), batch):  # records cached before z0 was stored: latents only
        chunk = todo_z[k:k + batch]
        z0 = latents(chunk)
        for j, s in enumerate(chunk):
            torch.save(z0[j].to(torch.float16).cpu().clone(), out / f"{s}.z0.pt")
    if todo_z:
        print(f"[cache] {bb_key}@{res} {cat}: stored z0 for {len(todo_z)} cached records", flush=True)
    t0, n = time.time(), 0
    for k in range(0, len(todo), batch):
        chunk = todo[k:k + batch]
        z0 = latents(chunk)
        tap = bb.tap(z0, [prompt] * len(chunk), cat_cfg["phrase"], [sid_seed(s) for s in chunk], t_tap, keep_all=True)
        for j, s in enumerate(chunk):
            rec = {key: [t[j].cpu().clone() for t in tap[key]] for key in ("feats", "attn_p", "attn_all")}
            torch.save(rec, out / f"{s}.pt")
            torch.save(z0[j].to(torch.float16).cpu().clone(), out / f"{s}.z0.pt")
        n += len(chunk)
        if k % (batch * 25) == 0:
            print(f"[cache] {bb_key}@{res} {cat}: {n}/{len(todo)} {(time.time()-t0)/max(1,n):.2f}s/img", flush=True)
    cond = bb.encode([prompt])
    tok = bb.phrase_tokens(prompt, cat_cfg["phrase"])
    torch.save({"text": cond["emb"][0].float().cpu(), "tok": tok}, out / "text.pt")
    any_rec = torch.load(out / f"{ids[0]}.pt")
    prev = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    meta = {"backbone": bb_key, "res": res, "t_tap": t_tap, "prompt": prompt, "n": len(ids),
            "in_ch": [int(f.shape[0]) for f in any_rec["feats"]],
            "strides": [res // int(f.shape[-1]) for f in any_rec["feats"]],
            "text_dim": int(cond["emb"].shape[-1]),
            "sec_per_img": (time.time() - t0) / n if n else prev.get("sec_per_img"), "z0": True}
    meta_f.write_text(json.dumps(meta, indent=1))
    print(f"[cache] done {out} {meta}")
    return out


class CachedSet(torch.utils.data.Dataset):
    def __init__(self, bb: str, res: int, cat: str, ids, t_tap: int = C.T_TAP):
        self.dir = cache_dir(bb, res, cat, t_tap)
        self.ids, self.cat, self.res = list(ids), cat, res
        self.meta = json.loads((self.dir / "meta.json").read_text())
        t = torch.load(self.dir / "text.pt")
        self.text = t["text"]
        self.tok_mask = torch.zeros(77)
        self.tok_mask[t["tok"]] = 1
        import os
        self.mem = None
        size_gb = sum((self.dir / f"{s}.pt").stat().st_size for s in self.ids if (self.dir / f"{s}.pt").exists()) / 2**30
        limit = float(os.environ.get("RDM_PRELOAD_MAX_GB", "40"))
        if os.environ.get("RDM_PRELOAD", "1") == "1" and size_gb <= limit:  # read each cache file once per run
            self.mem = {s: torch.load(self.dir / f"{s}.pt") for s in self.ids}
            bad = [s for s, r in self.mem.items() if not all(torch.isfinite(t).all() for k in ("feats", "attn_p") for t in r[k])]
            if bad:
                raise RuntimeError(f"non-finite tapped features in {len(bad)} cached images, e.g. {bad[:3]}; re-run the cache job")
        self.z0 = {s: torch.load(self.dir / f"{s}.z0.pt") for s in self.ids if (self.dir / f"{s}.z0.pt").exists()}
        if self.z0 and len(self.z0) != len(self.ids):
            raise RuntimeError(f"z0 missing for {len(self.ids) - len(self.z0)} cached images in {self.dir}; re-run the cache job")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        s = self.ids[i]
        rec = dict(self.mem[s]) if self.mem is not None else torch.load(self.dir / f"{s}.pt")
        _, m = load_pair(self.cat, s, self.res)
        rec["mask"] = torch.from_numpy(m)[None].float()
        rec["text"], rec["tok_mask"], rec["id"] = self.text, self.tok_mask, s
        if s in self.z0:
            rec["z0"] = self.z0[s]
        return rec


def collate(items):
    out = {k: [torch.stack([it[k][l] for it in items]) for l in range(len(items[0][k]))]
           for k in ("feats", "attn_p", "attn_all")}
    out["mask"] = torch.stack([it["mask"] for it in items])
    out["text"] = torch.stack([it["text"] for it in items])
    out["tok_mask"] = torch.stack([it["tok_mask"] for it in items])
    out["id"] = [it["id"] for it in items]
    if all("z0" in it for it in items):
        out["z0"] = torch.stack([it["z0"] for it in items])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True)
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--cats", nargs="+", default=list(C.CATEGORIES))
    ap.add_argument("--t", type=int, default=C.T_TAP)
    ap.add_argument("--which", nargs="+", default=["label", "test"])
    ap.add_argument("--limit", type=int, default=0, help="first N ids per split (smoke tests)")
    a = ap.parse_args(argv)
    from .backbones import Backbone
    bb = Backbone(a.bb)
    for cat in a.cats:
        build(a.bb, a.res, cat, tuple(a.which), a.t, backbone=bb, limit=a.limit)


if __name__ == "__main__":
    main(sys.argv[1:])
