"""Domain adapter of a diffusion backbone: low-rank (LoRA) weights on the attention projections of the U-Net.

Why: the frozen text-to-image backbones render highway scenes with the look of stock photographs or renderings
(saturated colours, clean asphalt, toy-like objects); surveillance frames have the colour response, compression,
haze, perspective, and scene layout of fixed CCTV cameras. The adapter is fitted on the real label images of
both categories, i.e. the same 300 frames per category that train the label branches (their masks are not
used), at the native resolution of the backbone, with captions in the camera frame of the prompts and the time
of day. It is applied only when sampling (generate.py merges it into the U-Net weights); the feature tap of real
and generated images and every decoder use the frozen U-Net, so the label branches are unchanged.

Output: ART/adapters/<bb>/adapter.pt (LoRA tensors and settings), RESULTS/adapters/<bb>.json (settings, loss
curve, sha1), RESULTS/adapters/<bb>_samples.jpg (the same prompts and seeds without and with the adapter).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from . import config as C

OBJECT = {"thrown": "debris lying in a lane", "pedestrian": "a person standing on the carriageway"}
SETTINGS = {   # rank, steps, micro-batch, accumulation, learning rate (all backbones: AdamW, wd 1e-2, clip 1.0)
    "sd21b": dict(rank=32, steps=2000, batch=4, accum=1, lr=1e-4),
    "sd21v": dict(rank=32, steps=2000, batch=4, accum=1, lr=1e-4),
    "sdxl": dict(rank=32, steps=1500, batch=2, accum=2, lr=1e-4),
}
CAPTION_DROP = 0.1


def adapter_path(bb_key: str) -> Path:
    return C.ART / "adapters" / bb_key / "adapter.pt"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / rank)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x, *a, **k):
        d = self.up(self.down(x.to(self.down.weight.dtype))) * self.scale
        return self.base(x, *a, **k) + d.to(x.dtype)


def _attention_linears(unet):
    from diffusers.models.attention_processor import Attention
    for name, m in unet.named_modules():
        if isinstance(m, Attention):
            for t in ("to_q", "to_k", "to_v"):
                if isinstance(getattr(m, t), (nn.Linear, LoRALinear)):
                    yield f"{name}.{t}", m, t
            if isinstance(m.to_out[0], (nn.Linear, LoRALinear)):
                yield f"{name}.to_out.0", m.to_out, 0


def inject(unet, rank: int, alpha: float):
    mods = {}
    for key, parent, attr in list(_attention_linears(unet)):
        base = parent[attr] if isinstance(attr, int) else getattr(parent, attr)
        w = LoRALinear(base, rank, alpha).to(base.weight.device)
        if isinstance(attr, int):
            parent[attr] = w
        else:
            setattr(parent, attr, w)
        mods[key] = w
    return mods


@torch.no_grad()
def merge(unet, path: Path, mult: float = 1.0) -> dict:
    """Merge a saved adapter into the U-Net weights (W += mult * alpha/r * up @ down). Returns its metadata."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta, state = ck["meta"], ck["state"]
    s = meta["alpha"] / meta["rank"] * mult
    n = 0
    for key, parent, attr in _attention_linears(unet):
        if key not in state:
            continue
        lin = parent[attr] if isinstance(attr, int) else getattr(parent, attr)
        d = (state[key]["up"].float() @ state[key]["down"].float()) * s
        lin.weight.add_(d.to(lin.weight.device, lin.weight.dtype))
        n += 1
    if n != len(state):
        raise RuntimeError(f"adapter {path}: merged {n} of {len(state)} layers")
    meta = dict(meta, merged_layers=n, mult=mult, sha1=hashlib.sha1(Path(path).read_bytes()).hexdigest())
    return meta


def caption(cat: str, img: np.ndarray):
    from .prompts import VIEW
    lum = float((0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).mean())
    return VIEW.format(o=f"{OBJECT[cat]}, {'at night' if lum < 70 else 'in daylight'}"), lum


def _sheet(rows, title):
    w = 256
    sheet = Image.new("RGB", (6 * w, len(rows) * w + 18), (255, 255, 255))
    for r, ims in enumerate(rows):
        for i, im in enumerate(ims[:6]):
            sheet.paste(im.resize((w, w)), (i * w, 18 + r * w))
    ImageDraw.Draw(sheet).text((4, 2), title, fill=(0, 0, 0))
    return sheet


def _samples(bb, prompts, res, steps=30):
    ims = []
    for i, p in enumerate(prompts):
        img, _ = bb.generate([p], res, [100000 + i], steps=steps)
        ims.append(Image.fromarray(img[0].permute(1, 2, 0).numpy()))
    return ims


def train(bb_key: str, seed: int = 0, steps: int = 0):
    from diffusers import DDPMScheduler
    from diffusers.models.attention_processor import AttnProcessor2_0
    from .backbones import Backbone
    from .cache import load_pair, splits
    st = dict(SETTINGS[bb_key])
    if steps:
        st["steps"] = steps
    random.seed(seed)
    torch.manual_seed(seed)
    res = C.BACKBONES[bb_key]["native"]
    bb = Backbone(bb_key)
    dev = bb.exec_device
    unet = bb.unet
    unet.set_attn_processor(AttnProcessor2_0())
    probe = json.loads((Path(__file__).resolve().parents[1] / "prompts" / "probe4.json").read_text())["variants"]["lock"]
    sample_prompts = [probe["thrown"][i] for i in (0, 10, 20)] + [probe["pedestrian"][i] for i in (0, 15, 30)]
    before = _samples(bb, sample_prompts, res)

    # ---- data: label images of both categories (masks unused), latents of the VAE posterior mean
    caps, lums, lat = [], [], []
    for cat in OBJECT:
        ids = splits(cat)["label"]
        eb = {512: 8, 768: 4}.get(res, 2)
        for k in range(0, len(ids), eb):
            xs = []
            for sid in ids[k:k + eb]:
                img, _ = load_pair(cat, sid, res)
                c, l = caption(cat, img)
                caps.append(c)
                lums.append(l)
                xs.append(torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1)
            lat.append(bb.encode_images(torch.stack(xs)).cpu())
    lat = torch.cat(lat)
    uniq = sorted(set(caps)) + [""]
    emb = {c: bb.encode([c]) for c in uniq}
    n = len(caps)
    print(f"[adapt] {bb_key}@{res}: {n} images, {len(uniq) - 1} captions, night {sum(l < 70 for l in lums)}", flush=True)

    # ---- LoRA on every attention projection; base frozen in fp16, adapter in fp32, fp16 autocast + grad scaling
    mods = inject(unet, st["rank"], st["rank"])
    params = []
    for m in mods.values():
        m.down.float()
        m.up.float()
        params += [m.down.weight, m.up.weight]
    for p in params:
        p.requires_grad_(True)
    unet.train()
    unet.enable_gradient_checkpointing()
    ns = DDPMScheduler.from_config(bb.pipe.scheduler.config)
    pred = ns.config.prediction_type
    opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")
    curve, t0, run = [], time.time(), []
    for step in range(1, st["steps"] + 1):
        for _ in range(st["accum"]):
            idx = random.sample(range(n), st["batch"])
            z0 = lat[idx].to(dev)
            noise = torch.randn_like(z0)
            t = torch.randint(0, ns.config.num_train_timesteps, (len(idx),), device=dev)
            zt = ns.add_noise(z0, noise, t)
            target = noise if pred == "epsilon" else ns.get_velocity(z0, noise, t)
            cs = [caps[i] if random.random() >= CAPTION_DROP else "" for i in idx]
            e = torch.cat([emb[c]["emb"] for c in cs])
            kw = {}
            if bb.cfg["family"] == "sdxl":
                tid = torch.tensor([[res, res, 0, 0, res, res]], device=dev, dtype=e.dtype).repeat(len(idx), 1)
                kw["added_cond_kwargs"] = {"text_embeds": torch.cat([emb[c]["pooled"] for c in cs]), "time_ids": tid}
            with torch.autocast("cuda", dtype=torch.float16):
                out = unet(zt.to(torch.float16), t, encoder_hidden_states=e, **kw).sample
            loss = F.mse_loss(out.float(), target.float()) / st["accum"]
            scaler.scale(loss).backward()
            run.append(loss.item() * st["accum"])
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            curve.append([step, float(np.mean(run))])
            run = []
        if step % 250 == 0:
            print(f"[adapt] {bb_key} step {step}/{st['steps']} loss {curve[-1][1]:.4f} {(time.time() - t0) / step:.2f}s/step",
                  flush=True)
    sec = time.time() - t0

    # ---- save (adapter tensors only) and sample the same prompts and seeds with the adapter
    state = {k: {"down": m.down.weight.detach().half().cpu(), "up": m.up.weight.detach().half().cpu()} for k, m in mods.items()}
    meta = {"bb": bb_key, "res": res, "rank": st["rank"], "alpha": st["rank"], "targets": "attention to_q/to_k/to_v/to_out",
            "n_images": n, "captions": uniq[:-1], "caption_drop": CAPTION_DROP, "steps": st["steps"], "batch": st["batch"],
            "accum": st["accum"], "lr": st["lr"], "seed": seed, "prediction": pred, "train_sec": round(sec, 1),
            "n_params": int(sum(p.numel() for p in params))}
    dst = adapter_path(bb_key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state": state}, dst)
    unet.disable_gradient_checkpointing()
    unet.eval()
    with torch.no_grad():
        after = _samples(bb, sample_prompts, res)
    out = C.RESULTS / "adapters"
    out.mkdir(parents=True, exist_ok=True)
    _sheet([before, after], f"{bb_key}@{res}: top = frozen backbone, bottom = with the domain adapter "
                            f"(same prompts and seeds, 30 steps)").save(out / f"{bb_key}_samples.jpg", quality=88)
    meta.update({"sha1": hashlib.sha1(dst.read_bytes()).hexdigest(), "curve": curve,
                 "device": torch.cuda.get_device_name(0)})
    (out / f"{bb_key}.json").write_text(json.dumps(meta, indent=1))
    print(f"[adapt] done {bb_key}: {len(mods)} layers, {meta['n_params']/1e6:.2f}M params, {sec/60:.1f} min", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True, choices=list(SETTINGS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0, help="override the number of optimisation steps (smoke tests)")
    a = ap.parse_args(argv)
    train(a.bb, a.seed, a.steps)


if __name__ == "__main__":
    main(sys.argv[1:])
