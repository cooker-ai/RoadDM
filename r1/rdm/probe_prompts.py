"""Viewpoint probe: which wording makes each backbone render an elevated highway CCTV view along the lanes?
Round 1: five request templates x two categories x three routed branches, 6 seeds, 30 steps, no negative prompt.
Round 2: three templates derived from the best round-1 wording (T3) with a negative prompt, on all six cells.
Round 3 (--preview): the first 12 images of the actual RoadDM sets (v4 'full' prompts, seeds 100000+i, K sampling
steps, fixed negative prompt of config.NEGATIVE) on the three routed cells, plus two variants on SD 2.1 at 768^2.
Contact sheets in RESULTS/probe/ (round 2: RESULTS/probe2/, round 3: RESULTS/probe3/)."""
import sys

import torch
from PIL import Image, ImageDraw

from . import config as C

OBJ = {"thrown": ["a cardboard box lying in a lane", "a car tyre lying in a lane", "scattered cargo lying in a lane"],
       "pedestrian": ["a person walking in a lane", "a pedestrian standing next to a stopped car", "a road worker in a high-visibility vest standing in a lane"]}
TEMPLATES = {
    "T1": "CCTV footage from a highway traffic camera mounted high above the road, looking along the lanes, {o}",
    "T2": "{o} on a multi-lane highway, view from a traffic surveillance camera on a gantry high above the road, looking along the road towards the horizon",
    "T3": "highway traffic camera image, high-angle view along a multi-lane expressway, {o}, cars in the distance",
    "T4": "surveillance camera footage of a motorway from a camera pole beside the road, high angle, looking down the carriageway, {o}",
    "T5": "elevated traffic CCTV view of an expressway, lane markings converging towards the horizon, {o}",
}
TEMPLATES2 = {
    "A": "highway traffic camera image, high-angle view along a multi-lane expressway, {o}, cars in the distance",
    "B": "highway traffic camera image, high-angle view along a multi-lane expressway towards the horizon, {o}, cars in the distance, sky at the top",
    "C": "traffic CCTV image of a multi-lane expressway from a camera mounted beside the road, the road recedes towards the horizon, {o}",
}
NEG = ("aerial view, top-down view, bird's-eye view, drone photo, satellite image, map, dashboard, car interior, windshield, "
       "text, watermark, logo")
CELLS = [("sd21b", 512), ("sd21v", 768), ("sdxl", 1024)]
CELLS2 = [("sd21b", 512), ("sd21v", 768), ("sd21v", 1024), ("sdxl", 512), ("sdxl", 768), ("sdxl", 1024)]


def preview():
    import json
    from pathlib import Path
    from .backbones import Backbone, free
    out = C.RESULTS / "probe3"
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1] / "prompts"
    pr = {c: json.loads((root / f"{c}_full.json").read_text())["prompts"] for c in OBJ}
    variants = {"neg": (C.NEGATIVE, None), "negside": (C.NEGATIVE + ", side view, low angle", None), "cfg9": (C.NEGATIVE, 9.0)}
    for bb_key, res in CELLS:
        bb = Backbone(bb_key)
        for cat in OBJ:
            for vk, (neg, cfg) in variants.items():
                if vk != "neg" and (bb_key, res) != ("sd21v", 768):
                    continue
                ims = []
                for i in range(12):
                    img, _ = bb.generate([pr[cat][i % len(pr[cat])]], res, [100000 + i], steps=C.STEPS, cfg=cfg, negative=[neg])
                    ims.append(Image.fromarray(img[0].permute(1, 2, 0).numpy()).resize((256, 256)))
                sheet = Image.new("RGB", (6 * 256, 2 * 256 + 18), (255, 255, 255))
                for i, im in enumerate(ims):
                    sheet.paste(im, ((i % 6) * 256, 18 + (i // 6) * 256))
                ImageDraw.Draw(sheet).text((4, 2), f"{bb_key}@{res} {cat} full prompts, seeds 100000-100011, {vk}", fill=(0, 0, 0))
                sheet.save(out / f"{bb_key}_{res}__{cat}__{vk}.jpg", quality=85)
                print("[probe3]", bb_key, res, cat, vk, flush=True)
        free(bb)
        torch.cuda.empty_cache()


def round4():
    """Viewpoint lock: the camera phrase of the request first, then the schema fields (from the v4 'full' outputs);
    negative prompt with crosswalk / zebra crossing / parking lot added (pedestrian prompts drew crosswalks)."""
    import json
    from pathlib import Path
    from .backbones import Backbone, free
    out = C.RESULTS / "probe4"
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(__file__).resolve().parents[1] / "prompts" / "probe4.json").read_text())
    neg = C.NEGATIVE + ", crosswalk, zebra crossing, parking lot"
    for bb_key, res in CELLS:
        bb = Backbone(bb_key)
        for cat in OBJ:
            for vk, per_cat in spec["variants"].items():
                if bb_key == "sdxl" and vk != "lock":
                    continue
                pr = per_cat[cat]
                ims = []
                for i in range(12):
                    img, _ = bb.generate([pr[i % len(pr)]], res, [100000 + i], steps=C.STEPS, negative=[neg])
                    ims.append(Image.fromarray(img[0].permute(1, 2, 0).numpy()).resize((256, 256)))
                sheet = Image.new("RGB", (6 * 256, 2 * 256 + 18), (255, 255, 255))
                for i, im in enumerate(ims):
                    sheet.paste(im, ((i % 6) * 256, 18 + (i // 6) * 256))
                ImageDraw.Draw(sheet).text((4, 2), f"{bb_key}@{res} {cat} {vk}: {pr[0][:150]}", fill=(0, 0, 0))
                sheet.save(out / f"{bb_key}_{res}__{cat}__{vk}.jpg", quality=85)
                print("[probe4]", bb_key, res, cat, vk, flush=True)
        free(bb)
        torch.cuda.empty_cache()


def main(argv):
    from .backbones import Backbone, free
    if "--preview" in argv:
        return preview()
    if "--round4" in argv:
        return round4()
    r2 = "--round2" in argv
    out = C.RESULTS / ("probe2" if r2 else "probe")
    out.mkdir(parents=True, exist_ok=True)
    cells, temps, neg = (CELLS2, TEMPLATES2, NEG) if r2 else (CELLS, TEMPLATES, None)
    loaded = {}
    for bb_key, res in cells:
        if bb_key not in loaded:
            for k in list(loaded):
                free(loaded.pop(k))
            torch.cuda.empty_cache()
            loaded[bb_key] = Backbone(bb_key)
        bb = loaded[bb_key]
        for cat, objs in OBJ.items():
            for tk, tpl in temps.items():
                prompts = [tpl.format(o=objs[i % len(objs)]) for i in range(6)]
                ims = []
                for i, p in enumerate(prompts):
                    img, _ = bb.generate([p], res, [900 + i], steps=30, negative=[neg] if neg else None)
                    ims.append(Image.fromarray(img[0].permute(1, 2, 0).numpy()).resize((256, 256)))
                sheet = Image.new("RGB", (6 * 256, 256 + 18), (255, 255, 255))
                for i, im in enumerate(ims):
                    sheet.paste(im, (i * 256, 18))
                ImageDraw.Draw(sheet).text((4, 2), f"{bb_key}@{res} {cat} {tk}{' +neg' if neg else ''}: {tpl[:140]}", fill=(0, 0, 0))
                sheet.save(out / f"{bb_key}_{res}__{cat}__{tk}.jpg", quality=85)
                print("[probe]", bb_key, res, cat, tk, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
