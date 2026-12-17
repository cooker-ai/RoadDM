"""Gantry-camera datasets (v3): preparation on the GPU server from the files fetched by rdm.rangezip.

  thrown      RAOD (Xu et al., IEEE Access 2024): highway ITS CCTV, official video-disjoint split, human boxes.
              Masks: SAM ViT-H prompted with each human box (highest-scoring proposal, clipped to the box grown
              by 4 px, union per frame); a frame is kept only if every box gives a mask covering 15-100 % of the
              box. The boxes are kept for box-level metrics.
  pedestrian  TUMTraf-Accid3nD (Zimmer et al., 2025): cameras on the gantry bridges S040/S050 of the A9
              motorway; released instance polygons of the class PEDESTRIAN (masks rasterised in
              tools/data_v3_pedestrian.py and committed under data_v3/pedestrian/masks); split by sequence.
Both: square crop of side H (frame height) containing the most annotated area; images saved at crop size.
Output per category under PREP/<cat>/: images/<id>.jpg, masks/<id>.png, boxes.json, manifest.csv, splits.json.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import config as C

REPO = Path(__file__).resolve().parents[1]
N_LABEL, N_TEST = C.N_LABEL, C.N_TEST


def _out(cat):
    d = C.PREP / cat
    for s in ("images", "masks"):
        (d / s).mkdir(parents=True, exist_ok=True)
    return d


def _splits(cat, pool, test, note, d):
    pool = sorted(pool)
    random.Random(0).shuffle(pool)
    test = sorted(test)
    random.Random(1).shuffle(test)
    sp = {"category": cat, "label": pool[:N_LABEL], "pool": pool, "test": test[:N_TEST],
          "n_pool_total": len(pool), "n_test_total": len(test), "note": note}
    (d / "splits.json").write_text(json.dumps(sp, indent=1))
    out = C.RESULTS / "data" / f"splits_{cat}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sp, indent=1))
    print(f"[{cat}] pool={len(pool)} test={len(test)} -> label={len(sp['label'])} test_used={len(sp['test'])}", flush=True)
    return sp


def crop_window(W, H, rects):
    """x0 of the HxH window covering the most annotated area (ties: closest to the centre of the annotations)."""
    if W <= H:
        return 0
    cx = np.mean([(r[0] + r[2]) / 2 for r in rects])
    best = None
    for x0 in range(0, W - H + 1, 8):
        cov = sum(max(0, min(r[2], x0 + H) - max(r[0], x0)) * (r[3] - r[1]) for r in rects)
        key = (cov, -abs(x0 + H / 2 - cx))
        if best is None or key > best[0]:
            best = (key, x0)
    return best[1]


def prep_thrown():
    import torch
    from transformers import SamModel, SamProcessor
    src = REPO / "data_v3" / "thrown"
    sel = json.loads((src / "selection.json").read_text())       # {"train": [...], "test": [...]} with boxes
    d = _out("thrown")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sam = C.MODELS / "sam_vit_huge"
    model = SamModel.from_pretrained(sam).to(dev).eval()
    proc = SamProcessor.from_pretrained(sam)
    rows, kept, qa, all_boxes = [], {"train": [], "test": []}, {}, {}
    for split in ("train", "test"):
        for k, it in enumerate(sel[split]):
            fn, W, H, bb = it["file"], it["w"], it["h"], it["boxes"]
            img = Image.open(C.DATA / "raw" / "raod" / split / fn).convert("RGB")
            assert img.size == (W, H), (fn, img.size)
            with torch.no_grad():
                inp = proc(img, input_boxes=[[[float(v) for v in b] for b in bb]], return_tensors="pt").to(dev)
                out = model(**inp, multimask_output=True)
                ms = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu(),
                                                             inp["reshaped_input_sizes"].cpu())[0]
            sc = out.iou_scores[0].float().cpu()
            m = np.zeros((H, W), bool)
            ok, ratios = True, []
            for j, (x1, y1, x2, y2) in enumerate(bb):
                mj = ms[j, int(sc[j].argmax())].numpy().astype(bool)
                clip = np.zeros_like(mj)
                clip[max(0, y1 - 4):min(H, y2 + 4), max(0, x1 - 4):min(W, x2 + 4)] = True
                mj &= clip
                r = float(mj.sum()) / max(1, (x2 - x1) * (y2 - y1))
                ratios.append(round(r, 3))
                ok &= 0.15 <= r <= 1.0
                m |= mj
            qa[fn] = ratios
            if not ok or not m.any():
                continue
            side = min(W, H)
            x0 = crop_window(W, H, bb)
            sid = fn[:-4]
            img.crop((x0, 0, x0 + side, H)).save(d / "images" / f"{sid}.jpg", quality=95)
            mc = m[:, x0:x0 + side]
            Image.fromarray(mc.astype(np.uint8) * 255).save(d / "masks" / f"{sid}.png")
            cb = [[max(0, x1 - x0), y1, min(side, x2 - x0), y2] for x1, y1, x2, y2 in bb if x2 > x0 and x1 < x0 + side]
            all_boxes[sid] = cb
            rows.append({"id": sid, "split": split, "group": it["video"], "w": side, "h": H, "crop_x0": x0,
                         "n_boxes": len(bb), "fg": round(float(mc.mean()), 6)})
            kept[split].append(sid)
            if k % 100 == 0:
                print(f"[thrown] {split} {k + 1}/{len(sel[split])} kept {len(kept[split])}", flush=True)
    with open(d / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (d / "boxes.json").write_text(json.dumps(all_boxes))
    res = C.RESULTS / "data" / "thrown"
    res.mkdir(parents=True, exist_ok=True)
    (res / "sam_qa.json").write_text(json.dumps({"ratios": qa, "selected": {s: len(sel[s]) for s in sel},
                                                 "kept": {s: len(kept[s]) for s in kept}}))
    shutil.copy(d / "manifest.csv", res / "manifest.csv")
    shutil.copy(d / "boxes.json", res / "boxes.json")
    sp = _splits("thrown", kept["train"], kept["test"],
                 "RAOD official video-disjoint split; <=2 frames per training video and <=5 per test video; masks from "
                 "box-prompted SAM ViT-H with a 15-100% box-coverage gate; square crop of side H", d)
    _contact(d, sp["test"][:24], res / "masks_contact.jpg")


def prep_pedestrian():
    src = REPO / "data_v3" / "pedestrian"
    man = list(csv.DictReader(open(src / "manifest.csv")))
    d = _out("pedestrian")
    pool, test, boxes = [], [], {}
    for r in man:
        sid = r["id"]
        img = Image.open(C.DATA / "raw" / "accid3nd" / r["image"]).convert("RGB")
        x0, side = int(r["crop_x0"]), int(r["h"])
        img.crop((x0, 0, x0 + side, side)).save(d / "images" / f"{sid}.jpg", quality=95)
        shutil.copy(src / "masks" / f"{sid}.png", d / "masks" / f"{sid}.png")
        boxes[sid] = json.loads(r["boxes_in_crop"])
        (test if r["split"] == "test" else pool).append(sid)
    (d / "boxes.json").write_text(json.dumps(boxes))
    shutil.copy(src / "manifest.csv", d / "manifest.csv")
    sp = _splits("pedestrian", pool, test, json.loads((src / "split_note.json").read_text())["note"], d)
    res = C.RESULTS / "data" / "pedestrian"
    res.mkdir(parents=True, exist_ok=True)
    _contact(d, sp["test"][:24], res / "masks_contact.jpg")


def _contact(d, ids, dst, tile=256):
    """Image | mask overlay contact sheet for visual QA."""
    cols = 6
    rows = (len(ids) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (0, 0, 0))
    for i, sid in enumerate(ids):
        im = np.asarray(Image.open(d / "images" / f"{sid}.jpg").convert("RGB").resize((tile, tile)), dtype=np.float32)
        m = np.asarray(Image.open(d / "masks" / f"{sid}.png").convert("L").resize((tile, tile), Image.NEAREST)) > 127
        im[m] = 0.45 * im[m] + 0.55 * np.array([255, 0, 0], np.float32)
        sheet.paste(Image.fromarray(im.astype(np.uint8)), ((i % cols) * tile, (i // cols) * tile))
    sheet.save(dst, quality=90)


def main(argv):
    for cat in argv or ["thrown", "pedestrian"]:
        {"thrown": prep_thrown, "pedestrian": prep_pedestrian}[cat]()


if __name__ == "__main__":
    main(sys.argv[1:])
