"""Build category 'pedestrian' (person on the motorway) from TUMTraf-Accid3nD, recorded by cameras on the gantry
bridges S040/S050 of the A9 motorway. Runs locally; writes the committed files data_v3/pedestrian/
{masks/*.png, manifest.csv, split_note.json, fetch.json}.

Frames: the 1-fps sample of all labelled frames (tools/data_v3_scan_accid3nd.py) that contain at least one
PEDESTRIAN with a box height >= 20 px, plus the frame half a second later when it also does (2-fps sample). Masks: the released 'full_mask' polygons of the PEDESTRIAN objects,
rasterised at 1920x1200, except vehicle occupants (a PEDESTRIAN box lying >= 80 % inside a vehicle box with its
lower edge above the lower 15 % of that box) and riders (>= 30 % of the box inside a motorcycle or bicycle box,
or a speed above 6 m/s, faster than running). Split by sequence (all cameras of a sequence on the same side): the sequences are taken
in a fixed hashed order into the test split until it holds >= 25 % of the frames. Square crop of side 1200 that
covers the most pedestrian box area.
"""
import concurrent.futures as cf
import csv
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / "rdm_local" / "raw_v3"
OUT = ROOT / "data_v3" / "pedestrian"
BASE = "https://nx21496.your-storageshare.de/public.php/webdav/accid3nd_dataset/"
AUTH = ("Zd4rwsMwwXMaXiK", "")
MIN_H = 20


def crop_window(W, H, rects):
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


def main():
    rows = [json.loads(l) for l in open(RAW / "accid3nd_scan.jsonl")]
    index = json.loads((RAW / "accid3nd_index.json").read_text())
    members = {z: {f for f, _ in v} for z, v in index.items()}
    streams = {}
    for z, v in index.items():
        for f, _ in v:
            if f.endswith(".json") and "/labels/" in f:
                streams.setdefault((z, f.rsplit("/", 1)[0]), []).append(f)
    pos_in_stream = {}
    for key, fs in streams.items():
        fs.sort()
        for i, f in enumerate(fs):
            pos_in_stream[(key[0], f)] = (key, i)
    cand = []
    for r in rows:
        peds = [o for o in r["objects"] if o["type"] == "PEDESTRIAN" and o["bbox"] and o["bbox"][3] >= MIN_H]
        if peds and r["image"]:
            cand.append(r)
            key, i = pos_in_stream[(r["zip"], r["label"])]       # the half-second neighbour (2-fps sample)
            fs = streams[key]
            if i + 12 < len(fs):
                lab = fs[i + 12]
                img = lab.replace("/labels/", "/images/").replace(".json", ".jpg")
                if img in members[r["zip"]]:
                    cand.append({"zip": r["zip"], "label": lab, "image": img, "objects": None})
    seqs = sorted({r["label"].split("/")[0] for r in cand}, key=lambda s: hashlib.md5(s.encode()).hexdigest())
    count = {s: sum(1 for r in cand if r["label"].startswith(s + "/")) for s in seqs}   # includes neighbours
    test_seqs, acc = [], 0
    for s in seqs:
        if acc >= 0.25 * len(cand):
            break
        test_seqs.append(s)
        acc += count[s]
    print("sequences", count, "test", test_seqs, flush=True)
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def zf(z):
        if not hasattr(local, "zs"):
            local.zs = {}
        if z not in local.zs:
            local.zs[z] = RemoteZip(BASE + z, auth=AUTH)
        return local.zs[z]

    def work(r):
        d = json.loads(zf(r["zip"]).read(r["label"]))
        W, H = 1920, 1200
        m = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(m)
        rects, tall, n_occupant = [], 0, 0

        def box(od):
            bb = (od.get("bbox") or [{}])[0].get("val")
            if not bb or bb[2] <= 1 or bb[3] <= 1:
                return None
            x, y, w, h = bb                  # boxes are stored as centre x, centre y, width, height
            return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]

        objs = [o.get("object_data", {}) for fr in d["openlabel"]["frames"].values() for o in fr.get("objects", {}).values()]
        vehicles = [b for b in (box(od) for od in objs if od.get("type") in ("CAR", "TRUCK", "BUS", "VAN", "TRAILER")) if b]
        cycles = [b for b in (box(od) for od in objs if od.get("type") in ("MOTORCYCLE", "BICYCLE")) if b]

        def inter(a, c):
            return max(0, min(a[2], c[2]) - max(a[0], c[0])) * max(0, min(a[3], c[3]) - max(a[1], c[1]))

        def speed(od):
            for n in (od.get("cuboid") or {}).get("attributes", {}).get("num", []):
                if n.get("name") == "speed":
                    return float(n.get("val") or 0)
            return 0.0

        for od in objs:
            if od.get("type") != "PEDESTRIAN":
                continue
            b = box(od)
            if b is None:
                continue
            area = (b[2] - b[0]) * (b[3] - b[1])
            # PEDESTRIAN also labels vehicle occupants seen through a window and riders of two-wheelers
            occupant = any(inter(b, v) >= 0.8 * area and b[3] < v[3] - 0.15 * (v[3] - v[1]) for v in vehicles)
            rider = any(inter(b, c) >= 0.3 * area for c in cycles) or speed(od) > 6.0
            if occupant or rider:
                n_occupant += 1
                continue
            for p in od.get("poly2d") or []:
                v = p.get("val") or []
                if len(v) >= 6:
                    dr.polygon(list(zip(v[0::2], v[1::2])), fill=255)
            rects.append(b)
            tall = max(tall, b[3] - b[1])
        ma = np.asarray(m) > 127
        if not ma.any() or not rects or tall < MIN_H:
            return None
        x0 = crop_window(W, H, rects)
        seq, _, cam, fn = r["label"].split("/")
        tag = {"s040_camera_basler_north_16mm": "n16", "s040_camera_basler_north_50mm": "n50",
               "s050_camera_basler_south_16mm": "s16", "s050_camera_basler_south_50mm": "s50"}.get(cam, cam)
        sid = f"{seq}_{tag}_{fn.split('_s0')[0]}"
        mc = ma[:, x0:x0 + H]
        if mc.sum() < 30:
            return None
        Image.fromarray(mc.astype(np.uint8) * 255).save(OUT / "masks" / f"{sid}.png")
        cb = [[round(max(0, a - x0), 1), round(b, 1), round(min(H, c - x0), 1), round(e, 1)] for a, b, c, e in rects
              if c > x0 and a < x0 + H]
        return {"id": sid, "split": "test" if seq in test_seqs else "train", "group": seq, "camera": cam, "n_removed_occupant_or_rider": n_occupant,
                "zip": r["zip"], "image": r["image"], "w": H, "h": H, "crop_x0": x0, "n_ped": len(cb),
                "fg": round(float(mc.mean()), 6), "boxes_in_crop": json.dumps(cb)}

    out = []
    with cf.ThreadPoolExecutor(8) as ex:
        for k, rec in enumerate(ex.map(work, cand)):
            if rec:
                out.append(rec)
            if k % 100 == 0:
                print(f"{k}/{len(cand)} kept {len(out)}", flush=True)
    out.sort(key=lambda r: r["id"])
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    n_tr = sum(r["split"] == "train" for r in out)
    note = (f"TUMTraf-Accid3nD, cameras on the gantry bridges S040/S050 of the A9; 2-fps sample of the labelled frames "
            f"with >=1 pedestrian of box height >= {MIN_H} px; released PEDESTRIAN polygons without vehicle occupants and riders; split by sequence "
            f"(test sequences {test_seqs}); square crop of side 1200")
    (OUT / "split_note.json").write_text(json.dumps({"note": note, "test_sequences": test_seqs,
                                                     "n_train": n_tr, "n_test": len(out) - n_tr}, indent=1))
    by_zip = {}
    for r in out:
        by_zip.setdefault(r["zip"], []).append(r["image"])
    (OUT / "fetch.json").write_text(json.dumps([{"url": BASE + z, "auth": "Zd4rwsMwwXMaXiK:", "inner": None,
                                                 "dest": "data/raw/accid3nd", "strip": "", "members": sorted(v)}
                                                for z, v in sorted(by_zip.items())], indent=1))
    print("kept", len(out), "train", n_tr, "test", len(out) - n_tr, flush=True)


if __name__ == "__main__":
    main()
