"""Pictures for the architecture figures (tools/fix_figures_v3.py) from the results branch, without hand selection.

Real frame ("Few Images" of Figure 1, attention thumbnails of Figure 3): the first saved real test image of the
thrown-object category (results/qual_real). Synthetic stacks: the first images of the routed RoadDM sets
(sampled with the domain adapter) whose Road-Decoder mask shows the anomaly; image--mask pairs: the first such image of
each routed set with its Road-Decoder mask overlaid in red.
usage: python tools/fig_images.py RESULTS_DIR OUT_DIR  -> OUT_DIR/images.json (+ composited pictures)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def overlay(img, mask, color=(220, 30, 30), alpha=0.5):
    a = np.asarray(img.convert("RGB")).astype(float)
    m = np.asarray(mask.convert("L").resize(img.size, Image.NEAREST)) > 127
    out = a.copy()
    out[m] = (1 - alpha) * a[m] + alpha * np.array(color)
    e = m ^ np.pad(m, 1, mode="edge")[2:, 1:-1] | m ^ np.pad(m, 1, mode="edge")[1:-1, 2:]
    out[e] = color
    return Image.fromarray(out.astype(np.uint8))


MIN_FG = 2e-4   # an example must show the anomaly: Road-Decoder mask covering at least 0.02 % of the pixels


def first(q: Path, k=0):
    """k-th image of the first twelve of a set when ordered by the area of its Road-Decoder mask, largest first (the
    anomaly is most visible; ties keep the generation order). The same fixed rule as the result figures, so no image is
    chosen by hand; images without a mask come last."""
    ids = sorted((p.name.split("_")[0] for p in q.glob("*_img.jpg")), key=int) if q.exists() else []
    def area(i):
        m = q / "road_full_s0" / f"{i}_mask.png"
        a = float((np.asarray(Image.open(m).convert("L")) > 127).mean()) if m.exists() else 0.0
        return a if a >= MIN_FG else 0.0
    order = sorted(ids, key=lambda i: (-area(i), int(i)))
    return order[k] if len(order) > k else None


def main(res: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    img = {}
    real = res / "qual_real" / "sd21b_512" / "thrown"
    rid = sorted(p.name[:-8] for p in real.glob("*_img.jpg"))[0] if real.exists() else None
    if rid:
        img["few"] = img["att_0"] = img["att_1"] = str(real / f"{rid}_img.jpg")
    def pick(cell, cat, k):
        q = res / "qual" / cell / cat / "full"
        i = first(q, k)
        return (q, i) if i is not None else (None, None)

    # synthetic stacks, back to front (the front card shows a thrown object)
    lo = [("sd21b_512", "thrown", 1), ("sd21b_512", "pedestrian", 0), ("sd21v_768", "pedestrian", 1),
          ("sd21b_512", "thrown", 0), ("sd21v_768", "pedestrian", 0), ("sd21v_768", "thrown", 0)]
    hi = [("sdxl_1024", "thrown", 2), ("sdxl_1024", "pedestrian", 2), ("sdxl_1024", "thrown", 1),
          ("sdxl_1024", "pedestrian", 1), ("sdxl_1024", "pedestrian", 0), ("sdxl_1024", "thrown", 0)]
    for g, spec in (("syn_lo", lo), ("syn_hi", hi)):
        for k, (cell, cat, j) in enumerate(spec):
            q, i = pick(cell, cat, j)
            if q is not None:
                img[f"{g}_{k}"] = str(q / f"{i}_img.jpg")
    # image--mask panels: two further images of the set behind the front image with its Road-Decoder mask
    for key, cell, cat in (("out_lo_thrown", "sd21v_768", "thrown"), ("out_lo_ped", "sd21v_768", "pedestrian"),
                           ("out_hi_thrown", "sdxl_1024", "thrown"), ("out_hi_ped", "sdxl_1024", "pedestrian")):
        for k, j in enumerate((2, 1, 0)):
            q, i = pick(cell, cat, j)
            if q is None:
                continue
            if k < 2:
                img[f"{key}_{k}"] = str(q / f"{i}_img.jpg")
                continue
            m = q / "road_full_s0" / f"{i}_mask.png"
            im = Image.open(q / f"{i}_img.jpg")
            o = overlay(im, Image.open(m)) if m.exists() else im
            dst = out / f"{key}_front.jpg"
            o.save(dst, quality=92)
            img[f"{key}_2"] = str(dst)
    (out / "images.json").write_text(json.dumps(img, indent=1))
    print(json.dumps(img, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
