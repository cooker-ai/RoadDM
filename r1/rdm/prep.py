"""Dataset preparation: unified image/mask folders, leakage-safe splits, manifests.

Output per category under PREP/<cat>/:
  images/<id>.jpg, masks/<id>.png (0/255), manifest.csv, splits.json
splits.json holds the fixed subsets used everywhere:
  label (N_LABEL ids from the training pool), pool (training pool), test (N_TEST ids).
Splits are group-wise (road segment / video sequence) so near-duplicate frames
never cross the train/test boundary.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import config as C

RAW = C.DATA / "raw"


def _out(cat):
    d = C.PREP / cat
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "masks").mkdir(parents=True, exist_ok=True)
    return d


def _save(d, sid, img: Image.Image, mask: np.ndarray):
    img.convert("RGB").save(d / "images" / f"{sid}.jpg", quality=95)
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(d / "masks" / f"{sid}.png")


def _write(d, rows, cat, pool_ids, test_ids, note):
    with open(d / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "split", "group", "w", "h", "fg"])
        w.writeheader()
        w.writerows(rows)
    rng = random.Random(0)
    pool = sorted(pool_ids)
    rng.shuffle(pool)
    test = sorted(test_ids)
    random.Random(1).shuffle(test)
    splits = {"category": cat, "label": pool[:C.N_LABEL], "pool": pool[:C.POOL_MAX],
              "test": test[:C.N_TEST], "n_pool_total": len(pool_ids), "n_test_total": len(test_ids),
              "note": note}
    (d / "splits.json").write_text(json.dumps(splits, indent=1))
    out = C.RESULTS / "data" / f"splits_{cat}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=1))
    print(f"[{cat}] pool={len(pool_ids)} test={len(test_ids)} -> label={len(splits['label'])} test_used={len(splits['test'])}")


def prep_crack():
    """CrackSeg9k (Kulkarni et al.): official train/test parquet; mask = value > 127."""
    import pyarrow.parquet as pq
    d = _out("crack")
    rows, pool, test = [], [], []
    for split, fn, cap in (("train", "train.parquet", C.POOL_MAX), ("test", "test.parquet", 10**9)):
        pf = pq.ParquetFile(RAW / "crackseg9k" / "data" / fn)
        k = 0
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["image", "mask"]).to_pylist():
                if split == "train" and len(pool) >= cap:
                    break
                sid = f"{split[:2]}{k:05d}"
                k += 1
                img = Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB")
                m = np.array(Image.open(io.BytesIO(base64.b64decode(r["mask"]))).convert("L")) > 127
                if m.sum() == 0:
                    continue
                _save(d, sid, img, m)
                rows.append({"id": sid, "split": split, "group": sid, "w": img.width, "h": img.height,
                             "fg": round(float(m.mean()), 5)})
                (pool if split == "train" else test).append(sid)
    _write(d, rows, "crack", pool, test, "CrackSeg9k official train/test; empty masks removed")


def prep_pothole():
    """Cracks and Potholes in Road Images (Passos et al. 2020); group = road segment id."""
    d = _out("pothole")
    z = zipfile.ZipFile(RAW / "passos" / "master.zip")
    raws = sorted(x for x in z.namelist() if x.endswith("_RAW.jpg"))
    items = []
    for x in raws:
        sid = x.split("/")[-2]
        parts = sid.split("_")
        group = parts[3] if len(parts) > 3 else parts[0]
        m = np.array(Image.open(z.open(x.replace("_RAW.jpg", "_POTHOLE.png"))).convert("L")) > 127
        if m.sum() < 64:
            continue
        items.append((sid, group, x, m))
    groups = sorted({g for _, g, _, _ in items}, key=lambda g: hashlib.md5(g.encode()).hexdigest())
    n_pos = len(items)
    test_groups, acc = set(), 0
    per_group = {g: sum(1 for it in items if it[1] == g) for g in groups}
    for g in groups:  # deterministic group order until ~25% of positives are held out
        if acc >= 0.25 * n_pos:
            break
        test_groups.add(g)
        acc += per_group[g]
    rows, pool, test = [], [], []
    for sid, g, x, m in items:
        img = Image.open(z.open(x)).convert("RGB")
        _save(d, sid, img, m)
        split = "test" if g in test_groups else "train"
        rows.append({"id": sid, "split": split, "group": g, "w": img.width, "h": img.height,
                     "fg": round(float(m.mean()), 5)})
        (test if split == "test" else pool).append(sid)
    _write(d, rows, "pothole", pool, test,
           f"positives only (>=64 px); group split by road segment; test groups={sorted(test_groups)}")


def prep_obstacle():
    """Lost and Found (Pinggera et al. 2016); official sequence-disjoint train/test.
    Fixed centre crop 1024x1024 (columns 512-1535); obstacle = labelId >= 2."""
    d = _out("obstacle")
    zi = zipfile.ZipFile(RAW / "lost_and_found" / "leftImg8bit.zip")
    zl = zipfile.ZipFile(RAW / "lost_and_found" / "gtCoarse.zip")
    labs = sorted(x for x in zl.namelist() if x.endswith("_gtCoarse_labelIds.png"))
    names = set(zi.namelist())
    rows, pool, test = [], [], []
    for lx in labs:
        split = "train" if "/train/" in lx else "test"
        ix = lx.replace("gtCoarse/", "leftImg8bit/").replace("_gtCoarse_labelIds.png", "_leftImg8bit.png")
        if ix not in names:
            continue
        lab = np.array(Image.open(zl.open(lx)))
        m = lab[:, 512:1536] >= 2
        if m.sum() < 50:
            continue
        seq = lx.split("/")[2]
        sid = Path(lx).name.replace("_gtCoarse_labelIds.png", "")
        if split == "train" and len(pool) >= C.POOL_MAX:
            continue
        img = Image.open(zi.open(ix)).convert("RGB").crop((512, 0, 1536, 1024))
        _save(d, sid, img, m)
        rows.append({"id": sid, "split": split, "group": seq, "w": 1024, "h": 1024, "fg": round(float(m.mean()), 5)})
        (pool if split == "train" else test).append(sid)
    _write(d, rows, "obstacle", pool, test, "official LAF train/test sequences; centre crop; obstacles >= 50 px")


def main(argv):
    todo = argv or ["crack", "pothole", "obstacle"]
    for cat in todo:
        {"crack": prep_crack, "pothole": prep_pothole, "obstacle": prep_obstacle}[cat]()


if __name__ == "__main__":
    main(sys.argv[1:])
