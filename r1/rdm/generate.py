"""Generate a synthetic set and record per-image cost.

Set = (backbone, resolution, category, prompt variant). Images go to ART/gen/<set>/<i>.jpg,
final latents to <i>.lat.pt (fp16), metadata to meta.jsonl; cost summary to
RESULTS/gen/<set>.json. Resumable: existing indices are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config as C


def set_name(bb, res, cat, pvar):
    return f"{bb}_{res}/{cat}/{pvar}"


def prompts_for(cat, pvar):
    p = C.RESULTS / "prompts" / f"{cat}_{pvar}.json"
    if not p.exists():
        p = Path(__file__).resolve().parents[1] / "prompts" / f"{cat}_{pvar}.json"
    return json.loads(p.read_text())["prompts"]


def rebuild_meta(out: Path, done, prompts, seed):
    """A run killed after saving images but before its buffered metadata reached the disk leaves images without a meta
    line. Image i always uses prompt i mod len(prompts) and seed seed + i, so the missing lines are rebuilt exactly;
    returns the rebuilt indices (idempotent)."""
    mfile = out / "meta.jsonl"
    have = {json.loads(l)["i"] for l in mfile.read_text(encoding="utf-8").splitlines() if l.strip()} if mfile.exists() else set()
    lost = sorted(i for i in done if i not in have)
    if lost:
        with open(mfile, "a", encoding="utf-8") as mf:
            for i in lost:
                mf.write(json.dumps({"i": i, "prompt": prompts[i % len(prompts)], "seed": seed + i, "sec": None,
                                     "rebuilt": True}) + "\n")
    return lost


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True)
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--cat", required=True)
    ap.add_argument("--pvar", default="full")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tag", default="", help="suffix of the set folder, e.g. _k20 for the steps sweep")
    ap.add_argument("--adapter", choices=["on", "off"], default="on",
                    help="merge the domain adapter of the backbone (rdm/adapt.py) for sampling")
    ap.add_argument("--adapter-mult", type=float, default=1.0)
    a = ap.parse_args(argv)
    from .adapt import adapter_path
    from .backbones import Backbone
    name = set_name(a.bb, a.res, a.cat, a.pvar + a.tag)
    out = C.ART / "gen" / name
    out.mkdir(parents=True, exist_ok=True)
    prompts = prompts_for(a.cat, a.pvar)
    ad = adapter_path(a.bb) if a.adapter == "on" else None
    if ad is not None and not ad.exists():
        raise SystemExit(f"domain adapter missing: {ad} (run rdm.adapt --bb {a.bb})")
    fp = {"prompts_sha1": hashlib.sha1(json.dumps(prompts).encode()).hexdigest(), "steps": a.steps, "seed": a.seed,
          "negative": C.NEGATIVE, "adapter": hashlib.sha1(ad.read_bytes()).hexdigest() if ad else None,
          "adapter_mult": a.adapter_mult if ad else None}
    fp_f = out / "_prompts.json"
    old = json.loads(fp_f.read_text()) if fp_f.exists() else None
    if old != fp:   # prompts or protocol changed (or unknown provenance): earlier images of this set are stale
        stale = [p for p in out.iterdir() if p.is_file()]
        for p in stale:
            p.unlink()
        if stale:
            print(f"[gen] {name}: prompt set changed, removed {len(stale)} stale files", flush=True)
    fp_f.write_text(json.dumps(fp))
    done = {int(p.stem.split(".")[0]) for p in out.glob("*.lat.pt")}
    lost = rebuild_meta(out, done, prompts, a.seed)
    if lost:
        print(f"[gen] {name}: rebuilt {len(lost)} lost meta lines", flush=True)
    todo = [i for i in range(a.n) if i not in done]
    print(f"[gen] {name}: {len(done)} done, {len(todo)} to go, {len(prompts)} prompts", flush=True)
    if todo:
        bb = Backbone(a.bb)
        ad_meta = None
        if ad is not None:
            from .adapt import merge
            ad_meta = merge(bb.unet, ad, a.adapter_mult)
            print(f"[gen] {name}: domain adapter merged ({ad_meta['merged_layers']} layers, x{a.adapter_mult})", flush=True)
        times, peaks = [], []
        with open(out / "meta.jsonl", "a", encoding="utf-8") as mf:
            for k in range(0, len(todo), a.batch):
                idx = todo[k:k + a.batch]
                pr = [prompts[i % len(prompts)] for i in idx]
                seeds = [a.seed + i for i in idx]
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.time()
                img, lat = bb.generate(pr, a.res, seeds, steps=a.steps)
                if not torch.isfinite(lat).all():
                    raise RuntimeError(f"non-finite latents for images {idx}; generation is numerically unstable on this device")
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    peaks.append(torch.cuda.max_memory_allocated() / 2**30)
                dt = (time.time() - t0) / len(idx)
                times.append(dt)
                for j, i in enumerate(idx):
                    Image.fromarray(img[j].permute(1, 2, 0).numpy()).save(out / f"{i}.jpg", quality=95)
                    torch.save(lat[j].to(torch.float16), out / f"{i}.lat.pt")
                    mf.write(json.dumps({"i": i, "prompt": pr[j], "seed": seeds[j], "sec": round(dt, 3)}) + "\n")
                mf.flush()
                os.fsync(mf.fileno())
                if k % 20 == 0:
                    print(f"[gen] {name} {k+len(idx)}/{len(todo)} {np.mean(times):.2f}s/img", flush=True)
        warm = times[2:] if len(times) > 4 else times
        cost = {"set": name, "bb": a.bb, "res": a.res, "cat": a.cat, "pvar": a.pvar, "n": a.n, "steps": a.steps,
                "adapter": (ad_meta or {}).get("sha1"), "adapter_mult": a.adapter_mult if ad_meta else None,
                "sec_per_img_mean": float(np.mean(warm)), "sec_per_img_sd": float(np.std(warm)),
                "peak_gb": float(max(peaks)) if peaks else None,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        dst = C.RESULTS / "gen" / f"{name.replace('/', '__')}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        prev = json.loads(dst.read_text()) if dst.exists() else {}
        if prev.get("sec_per_img_mean") and len(done) > 0:
            cost["sec_per_img_mean_prev"] = prev["sec_per_img_mean"]
        dst.write_text(json.dumps(cost, indent=1))
        print(f"[gen] done {name}: {cost}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
