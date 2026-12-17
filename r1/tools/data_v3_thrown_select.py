"""Select the RAOD frames for category 'thrown' (run locally on the downloaded zip; writes the committed files
data_v3/thrown/selection.json and data_v3/thrown/fetch.json). Masks are made on the GPU server by
rdm.prep_v3 (box-prompted SAM ViT-H).

Rule: frames with at least one box whose shorter side is >= 12 px; at most 2 frames per training video and
5 per test video, evenly spaced over the video.
"""
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / "rdm_local" / "raw_v3" / "RAOD-benchmark.zip"
OUT = ROOT / "data_v3" / "thrown"
URL = "https://drive.usercontent.google.com/download?id=1WsaBYKtHT55_bdx0JW2vohxsXjFYMdh9&export=download&confirm=t"
XML = {"train": "RAOD-benchmark/spill_xmls_train_mosaic.zip", "test": "RAOD-benchmark/spill_xmls_test_mosaic.zip"}
IMG = {"train": "RAOD-benchmark/spill_images_train_mosaic.zip", "test": "RAOD-benchmark/spill_images_test_mosaic.zip"}
PER_VIDEO = {"train": 2, "test": 5}
MIN_SIDE = 12


def video_of(fn):
    return fn.rsplit("_", 1)[0]


def frame_no(fn):
    return int(fn.rsplit("_", 1)[1].split(".")[0])


def main():
    outer = zipfile.ZipFile(RAW)
    sel, fetch = {}, []
    for split in ("train", "test"):
        zx = zipfile.ZipFile(io.BytesIO(outer.read(XML[split])))
        frames = {}
        for n in zx.namelist():
            if not n.endswith(".xml"):
                continue
            r = ET.fromstring(zx.read(n))
            fn = r.findtext("filename")
            W, H = int(r.findtext("size/width")), int(r.findtext("size/height"))
            bb = []
            for o in r.findall("object"):
                b = o.find("bndbox")
                x1, y1, x2, y2 = (int(round(float(b.findtext(k)))) for k in ("xmin", "ymin", "xmax", "ymax"))
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if x2 > x1 and y2 > y1:
                    bb.append([x1, y1, x2, y2])
            if bb and any(min(x2 - x1, y2 - y1) >= MIN_SIDE for x1, y1, x2, y2 in bb):
                frames[fn] = {"file": fn, "video": video_of(fn), "w": W, "h": H, "boxes": bb}
        by_vid = {}
        for fn in frames:
            by_vid.setdefault(video_of(fn), []).append(fn)
        out = []
        for v in sorted(by_vid, key=lambda s: int(s.split("_")[1])):
            fs = sorted(by_vid[v], key=frame_no)
            k = min(PER_VIDEO[split], len(fs))
            idx = sorted({round(i * (len(fs) - 1) / max(1, k - 1)) for i in range(k)})
            out += [frames[fs[i]] for i in idx]
        sel[split] = out
        prefix = IMG[split].split("/")[-1][:-4] + "/"
        fetch.append({"url": URL, "auth": None, "inner": IMG[split], "dest": f"data/raw/raod/{split}", "strip": prefix,
                      "members": [prefix + it["file"] for it in out]})
        print(split, "videos", len(by_vid), "selected", len(out), "boxes", sum(len(it["boxes"]) for it in out))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(sel))
    (OUT / "fetch.json").write_text(json.dumps(fetch, indent=1))


if __name__ == "__main__":
    main()
