"""Cost per generated image-mask pair for every backbone x resolution cell (E2/E5).

For each cell on the executing GPU: sampling time (60 steps, batch 1, 3 warm-up + 10 timed),
peak allocated memory, feature-tap time and label-branch time (20 timed passes each).
Writes RESULTS/cost/cost_<gpu>.json.
"""
from __future__ import annotations

import json
import re
import sys
import time

import torch

from . import config as C
from .backbones import Backbone, free
from .decoders import build

CELLS = [("sd21b", 512), ("sd21v", 768), ("sdxl", 1024), ("sdxl", 512), ("sdxl", 768), ("sd21v", 1024)]


def timed(fn, n, warm):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(n):
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        t.append(time.time() - t0)
    return sum(t) / len(t)


def main(argv=None):
    out = []
    gpu = torch.cuda.get_device_name(0)
    for bb_key, res in CELLS:
        bb = Backbone(bb_key)
        prompt = "a cardboard box lying in a highway lane, seen from a surveillance camera on an overhead gantry, 4k"
        torch.cuda.reset_peak_memory_stats()
        s_gen = timed(lambda: bb.generate([prompt], res, [7], steps=C.STEPS), 10, 3)
        peak = torch.cuda.max_memory_allocated() / 2**30
        z = torch.randn(1, 4, res // 8, res // 8)
        cat = "thrown"
        tap = {}

        def do_tap():
            tap.update(bb.tap(z, [C.CATEGORIES[cat]["tap_prompt"]], C.CATEGORIES[cat]["phrase"], [1], C.T_TAP, keep_all=False))
        s_tap = timed(do_tap, 20, 3)
        dec_ms, params = None, None
        ck = C.ART / "decoders" / f"{bb_key}_{res}" / cat / "road_full_s0.pt"
        meta_p = C.CACHE / f"{bb_key}_{res}_t{C.T_TAP}" / cat / "meta.json"
        if ck.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            tx = torch.load(meta_p.parent / "text.pt")
            tok_mask = torch.zeros(1, 77)
            tok_mask[0, tx["tok"]] = 1
            ckd = torch.load(ck, map_location="cuda")
            m = build("road_full", meta["in_ch"], meta["strides"], meta["text_dim"],
                      p4=ckd["rec"].get("p4") or "up").cuda().eval()
            m.load_state_dict(ckd["state"])
            params = sum(p.numel() for p in m.parameters()) / 1e6
            from .vaefeat import VAEHighRes, attach
            vhr = VAEHighRes(bb_key, "cuda") if m.needs_hr else None
            batch = {"feats": tap["feats"], "attn_p": tap["attn_p"], "text": tx["text"][None].cuda(), "tok_mask": tok_mask.cuda(),
                     "z0": z.cuda()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):  # VAE map + decoder
                dec_ms = 1000 * timed(lambda: m(attach(dict(batch), vhr), res), 20, 3)
            del vhr
        n_bb = sum(p.numel() for mod in (bb.pipe.unet, bb.pipe.vae, bb.pipe.text_encoder, getattr(bb.pipe, "text_encoder_2", None))
                   if mod is not None for p in mod.parameters()) / 1e6
        rec = {"backbone": bb_key, "res": res, "gpu": gpu, "steps": C.STEPS, "sampling_s": round(s_gen, 3), "peak_gb": round(peak, 2),
               "tap_ms": round(1000 * s_tap, 1), "decoder_ms": None if dec_ms is None else round(dec_ms, 1),
               "decoder_params_M": params, "backbone_params_M": round(n_bb, 1)}
        if dec_ms is not None:
            rec["pairs_per_gpu_hour"] = round(3600 / (s_gen + (1000 * s_tap + dec_ms) / 1000), 1)
        print(json.dumps(rec), flush=True)
        out.append(rec)
        free(bb)
    tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu)
    dst = C.RESULTS / "cost" / f"cost_{tag}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
