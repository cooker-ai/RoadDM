"""Index the TUMTraf-Accid3nD release (five zips on a public WebDAV share) without downloading it and
collect, from a 1-fps sample of the label files, the frames that contain pedestrians or other objects.

The zips are read through HTTP range requests (remotezip); only the label JSON files are fetched.
Output: ~/rdm_local/raw_v3/accid3nd_index.json (per-zip member lists) and accid3nd_scan.jsonl
(one line per sampled frame: zip, label member, image member, objects with class, bbox, mask polygon length).
"""
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
from pathlib import Path

from remotezip import RemoteZip

BASE = "https://nx21496.your-storageshare.de/public.php/webdav/accid3nd_dataset/"
AUTH = ("Zd4rwsMwwXMaXiK", "")
OUT = Path.home() / "rdm_local" / "raw_v3"
OUT.mkdir(parents=True, exist_ok=True)
ZIPS = [f"train{i}.zip" for i in range(1, 6)]
STEP = int(os.environ.get("ACC_STEP", "25"))     # 25 Hz labels -> 1 frame per second per camera

index_f = OUT / "accid3nd_index.json"
if index_f.exists():
    index = json.loads(index_f.read_text())
else:
    index = {}
    for z in ZIPS:
        with RemoteZip(BASE + z, auth=AUTH) as rz:
            index[z] = [(i.filename, i.file_size) for i in rz.infolist()]
        print(z, len(index[z]), flush=True)
    index_f.write_text(json.dumps(index))

jobs = []
for z, members in index.items():
    labs = sorted(f for f, _ in members if f.endswith(".json") and "/labels/" in f)
    imgs = {f for f, _ in members if f.endswith(".jpg")}
    by_cam = {}
    for f in labs:
        by_cam.setdefault(f.rsplit("/", 1)[0], []).append(f)
    for cam, fs in by_cam.items():
        for f in fs[::STEP]:
            img = f.replace("/labels/", "/images/").replace(".json", ".jpg")
            jobs.append((z, f, img if img in imgs else None))
print("sampled label files:", len(jobs), flush=True)

scan_f = OUT / "accid3nd_scan.jsonl"
done = set()
if scan_f.exists():
    for line in scan_f.read_text().splitlines():
        try:
            done.add(json.loads(line)["label"])
        except Exception:
            pass
jobs = [j for j in jobs if j[1] not in done]
lock = threading.Lock()
local = threading.local()


def zip_for(z):
    zs = getattr(local, "zs", None)
    if zs is None:
        zs = local.zs = {}
    if z not in zs:
        zs[z] = RemoteZip(BASE + z, auth=AUTH)
    return zs[z]


def work(job):
    z, lab, img = job
    for attempt in range(4):
        try:
            d = json.loads(zip_for(z).read(lab))
            break
        except Exception as e:
            local.zs = None
            time.sleep(2 + 3 * attempt)
    else:
        return None
    objs = []
    for fr in d["openlabel"]["frames"].values():
        for o in fr.get("objects", {}).values():
            od = o.get("object_data", {})
            bb = (od.get("bbox") or [{}])[0].get("val")
            poly = (od.get("poly2d") or [{}])[0].get("val") or []
            sp = None
            for n in (od.get("cuboid") or {}).get("attributes", {}).get("num", []):
                if n.get("name") == "speed":
                    sp = n.get("val")
            objs.append({"type": od.get("type"), "bbox": bb, "npoly": len(poly) // 2, "speed": sp})
    return {"zip": z, "label": lab, "image": img, "objects": objs}


t0 = time.time()
with cf.ThreadPoolExecutor(8) as ex, open(scan_f, "a") as out:
    for k, rec in enumerate(ex.map(work, jobs)):
        if rec is not None:
            with lock:
                out.write(json.dumps(rec) + "\n")
        if k % 200 == 0:
            print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
print("scan done", flush=True)
