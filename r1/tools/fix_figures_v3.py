"""Domain edits of the architecture figures for the gantry-camera revision (data v3, prompts v4).

Input: the figures produced by tools/fix_figures.py (V5/_work/figs/orig). Output: V5/_work/figs.
fig1: prompt lists name the two evaluated categories (thrown object, pedestrian); the pothole photographs are
      replaced by a real RAOD surveillance frame ("Few Images") and by RoadDM samples of the routed branches
      (synthetic stacks, and image--mask pairs labelled "Thrown object" / "Pedestrian").
fig2: example sentence, resolution field (non-numeric quality descriptor), category field, style field (lighting,
      weather, time of day) and the knowledge request follow the v5 prompt pipeline (the four fields replace the anomaly
      phrase of the request; its camera phrase is kept verbatim, see the caption).
fig3: prompt boxes name the two categories; the attention thumbnails show a highway surveillance frame;
      the 1/4 level names its source when the VAE-decoder map is used (P4 = 'vae'); the masked attention of panel B
      takes Q from the queries and K, V from the image features, and panel C labels A^{l-1} and Q_c^{l+1} (Eq. 4).
Every edit is logged to figure_edits_v3.json. Text is set in Carlito at the original size and colour.
Usage: python tools/fix_figures_v3.py <src_dir> <dst_dir> [images.json]
images.json maps slot names to image files: few, syn_lo_{0..5}, syn_hi_{0..5}, out_{lo,hi}_{thrown,ped}_{0..2} (front card
last, mask overlaid), att_{0,1}; a group whose slots are incomplete keeps its previous pictures.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pymupdf as fitz
from PIL import Image

REG = "/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf"
FR, FB = fitz.Font(fontfile=REG), fitz.Font(fontfile=BOLD)
LOG = []


def lines(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            t = "".join(s["text"] for s in l["spans"])
            if t.strip():
                out.append({"text": t, "bbox": fitz.Rect(l["bbox"]), "dir": l["dir"], "spans": l["spans"]})
    return out


def find(page, pred):
    return [l for l in lines(page) if pred(l["text"].strip())]


def box_of(page, r):
    boxes = [d for d in page.get_drawings() if d.get("fill") is not None and fitz.Rect(d["rect"]).contains(r)
             and fitz.Rect(d["rect"]).width < page.rect.width * 0.9]
    return fitz.Rect(min(boxes, key=lambda d: fitz.Rect(d["rect"]).get_area())["rect"]) if boxes else None


def erase(page, rects):
    for r in rects:
        page.add_redact_annot(fitz.Rect(r) + (-0.5, -0.5, 0.5, 0.5), fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)


def put(page, x, y, runs, size, rotate=0, color=(0, 0, 0)):
    """runs: [(text, bold)] set left to right from the baseline origin (x, y); rotate=90 reads bottom to top."""
    for text, bold in runs:
        f = BOLD if bold else REG
        page.insert_text((x, y), text, fontsize=size, fontname="carb" if bold else "carr", fontfile=f, color=color,
                         rotate=rotate)
        L = (FB if bold else FR).text_length(text, fontsize=size)
        if rotate == 90:
            y -= L
        else:
            x += L


def width(runs, size):
    return sum((FB if b else FR).text_length(t, fontsize=size) for t, b in runs)


def replace_block(page, old_lines, new_lines, size, box=None, vertical=False, center=True):
    """Replace a block of text lines by new lines (each a list of runs), centred in the old block (or box)."""
    erase(page, [l["bbox"] for l in old_lines])
    if vertical:
        xs = [l["spans"][0]["origin"][0] for l in old_lines]
        step = (xs[-1] - xs[0]) / (len(xs) - 1) if len(xs) > 1 else size * 1.2
        mid_x = (xs[0] + xs[-1]) / 2
        n = len(new_lines)
        x0 = mid_x - step * (n - 1) / 2
        yc = sum((l["bbox"].y0 + l["bbox"].y1) / 2 for l in old_lines) / len(old_lines)
        for i, runs in enumerate(new_lines):
            L = width(runs, size)
            put(page, x0 + i * step, yc + L / 2, runs, size, rotate=90)
    else:
        ys = [l["spans"][0]["origin"][1] for l in old_lines]
        step = (ys[-1] - ys[0]) / (len(ys) - 1) if len(ys) > 1 else size * 1.2
        mid_y = (ys[0] + ys[-1]) / 2
        n = len(new_lines)
        y0 = mid_y - step * (n - 1) / 2
        ref = box or fitz.Rect(min(l["bbox"].x0 for l in old_lines), 0, max(l["bbox"].x1 for l in old_lines), 0)
        for i, runs in enumerate(new_lines):
            L = width(runs, size)
            x = ref.x0 + (ref.width - L) / 2 if center else old_lines[0]["bbox"].x0
            put(page, x, y0 + i * step, runs, size)
    LOG.append({"op": "text", "old": [l["text"] for l in old_lines], "new": ["".join(t for t, _ in r) for r in new_lines],
                "size": round(size, 2)})


def fit(options, size, avail):
    for o in options:
        if width(o, size) <= avail:
            return o
    return options[-1]


# ------------------------------------------------------------------------------------------- images
def jpeg(path, w, h, gray=False):
    im = Image.open(path).convert("L" if gray else "RGB")
    s = min(im.width / w, im.height / h)
    cw, ch = int(w * s), int(h * s)
    l, t = (im.width - cw) // 2, (im.height - ch) // 2
    im = im.crop((l, t, l + cw, t + ch)).resize((max(w, 64) * 2, max(h, 64) * 2), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return b.getvalue()


def replace_xref(page, xref, path, gray=False):
    info = [i for i in page.get_image_info(xrefs=True) if i["xref"] == xref]
    w, h = (info[0]["width"], info[0]["height"]) if info else (256, 256)
    page.replace_image(xref, stream=jpeg(path, w, h, gray))
    LOG.append({"op": "image_xref", "xref": xref, "src": str(path)})


def overlay(page, rect, path):
    r = fitz.Rect(rect)
    page.insert_image(r, stream=jpeg(path, int(r.width), int(r.height)), keep_proportion=False)
    LOG.append({"op": "image_overlay", "rect": [round(v, 1) for v in r], "src": str(path)})


def swap_encoders(page):
    """Swap the model names under 'Text Encoder 1/2' of the SDXL branches (vertical labels)."""
    big = find(page, lambda t: t == "(OpenCLIP ViT-bigG)")
    vitl = find(page, lambda t: t == "(OpenAI CLIP ViT-L)")
    if len(big) != len(vitl) or not big:
        print(f"[fig] encoder labels not paired ({len(big)} bigG, {len(vitl)} ViT-L): unchanged", flush=True)
        return
    for l in big + vitl:
        new = "(OpenAI CLIP ViT-L)" if l["text"].strip() == "(OpenCLIP ViT-bigG)" else "(OpenCLIP ViT-bigG)"
        replace_block(page, [l], [[(new, False)]], l["spans"][0]["size"], vertical=abs(l["dir"][1]) > 0.5)
        LOG.append({"op": "text", "old": [l["text"].strip()], "new": [new], "size": l["spans"][0]["size"]})


# ------------------------------------------------------------------------------------------- figures
def fig1(src, dst, img):
    doc = fitz.open(src)
    page = doc[0]
    # SD 2.1 branch prompt (one vertical line)
    l = find(page, lambda t: t.startswith("Prompt1: Pothole, Crack"))
    replace_block(page, l, [[("Prompt1: Thrown object, Pedestrian", False)]], l[0]["spans"][0]["size"], vertical=True)
    # SDXL branch prompts (four vertical lines each)
    for tag in ("Prompt1", "Prompt2"):
        head = find(page, lambda t, g=tag: t.startswith(f"{g}: Pothole"))[0]
        x = head["bbox"].x0
        col = [l for l in lines(page) if abs(l["dir"][1]) > 0.5 and x - 2 <= l["bbox"].x0 <= x + 120 and l["bbox"].y1 < 300
               and any(k in l["text"] for k in (tag, "Crack", "Accident", "Thrown"))]
        col.sort(key=lambda l: l["bbox"].x0)
        replace_block(page, col, [[(f"{tag}: Thrown", False)], [("object, Pedestrian", False)]], 24.0, vertical=True)
    # mask labels
    for old, new in (("Pothole", "Thrown object"), ("Traffic cone", "Pedestrian")):
        for l in find(page, lambda t, o=old: t == o):
            c = (l["bbox"].x0 + l["bbox"].x1) / 2
            size = l["spans"][0]["size"]
            erase(page, [l["bbox"]])
            L = width([(new, False)], size)
            put(page, c - L / 2, l["spans"][0]["origin"][1], [(new, False)], size)
            LOG.append({"op": "text", "old": [old], "new": [new], "size": size})
    # domain adapter of the synthesis branches (panel B): merged for sampling only
    flakes = []
    for i in page.get_image_info(xrefs=True):     # snowflakes (about 37 pt wide) of the two panel-B U-Nets
        r = fitz.Rect(i["bbox"])
        if r.x0 > 800 and 560 < r.y0 < 600 and 30 < r.width < 45 and not any(abs(r.x0 - f.x0) < 3 for f in flakes):
            flakes.append(r)
    for r in flakes:
        size = 15.0
        txt = "+ domain adapter"
        put(page, r.x1 + 5, r.y0 + 23, [(txt, False)], size, color=(0.85, 0.35, 0.05))
        LOG.append({"op": "text_add", "new": txt, "near": [round(v) for v in r], "size": size})
    # pictures. The original figure reuses six image objects (xrefs 63-68) in both synthetic stacks and in all four
    # image--mask panels of panel B, so the cards are removed (images only; text, icons and line art stay) and every card
    # is redrawn, back to front, from its own RoadDM sample: SD 2.1 samples in the 512/768 stack, SDXL samples in the
    # 1024 stack, and three images of the matching set in each image--mask panel (front card with its mask overlaid).
    if img.get("few"):
        replace_xref(page, 8, img["few"])
    infos = page.get_image_info(xrefs=True)
    cards = [fitz.Rect(i["bbox"]) for i in infos if i["xref"] in (63, 64, 65, 66, 67, 68)]
    groups = {"syn_lo": [r for r in cards if r.y0 < 600], "syn_hi": [r for r in cards if 700 < r.y0 < 1050]}
    outs = sorted([r for r in cards if r.y0 > 1100], key=lambda r: r.x0)
    for k, key in enumerate(("out_lo_thrown", "out_lo_ped", "out_hi_thrown", "out_hi_ped")):
        groups[key] = sorted(outs[3 * k:3 * k + 3], key=lambda r: cards.index(r))
    have = {g: [img.get(f"{g}_{k}") for k in range(len(rs))] for g, rs in groups.items()}
    todo = {g: rs for g, rs in groups.items() if rs and all(have[g])}
    if todo:
        for rs in todo.values():
            for r in rs:
                page.add_redact_annot(r, fill=False)
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                              text=fitz.PDF_REDACT_TEXT_NONE)
        for g, rs in todo.items():
            for r, path in zip(rs, have[g]):          # drawing order of the original cards: back to front
                page.insert_image(r, stream=jpeg(path, int(r.width), int(r.height)), keep_proportion=False)
                LOG.append({"op": "card", "group": g, "rect": [round(v, 1) for v in r], "src": str(path)})
    missing = [g for g, rs in groups.items() if rs and not all(have[g])]
    if missing:
        print(f"[fig1] slots missing for {missing}: those cards keep the previous pictures", flush=True)
    mt = Path(dst).parent / "missing_tiles.json"   # shared with make_figures.py; the final build refuses missing tiles
    prev = [m for m in (json.loads(mt.read_text()) if mt.exists() else []) if not m.startswith("fig1:")]
    mt.write_text(json.dumps(prev + [f"fig1:{g}" for g in missing], indent=1))
    # SDXL text encoders in diffusers: encoder 1 = OpenAI CLIP ViT-L, encoder 2 = OpenCLIP ViT-bigG
    swap_encoders(page)
    for l in find(page, lambda t: t == "Concate"):
        size = l["spans"][0]["size"]
        erase(page, [l["bbox"]])
        put(page, l["bbox"].x0, l["spans"][0]["origin"][1], [("Concat", False)], size)
        LOG.append({"op": "text", "old": ["Concate"], "new": ["Concat"], "size": size})
    doc.ez_save(dst)


def fig2(src, dst, img):
    doc = fitz.open(src)
    page = doc[0]
    size = 21.24
    l = find(page, lambda t: t.startswith("Example sentence"))
    replace_block(page, l, [[("Example sentence", True),
                             (": A small cardboard box lying in the right lane, sharp, thrown object, overcast daylight.", False)]],
                  size, center=False)
    l = find(page, lambda t: t.startswith("Consideration: 4K"))
    replace_block(page, l, [[("Consideration", True), (": sharp, highly detailed (no pixel counts)...", False)]], size,
                  box=box_of(page, l[0]["bbox"]))
    a = find(page, lambda t: t.startswith("Consideration: Pothole"))
    b = find(page, lambda t: t.startswith("Traffic cone, Accident"))
    bx = box_of(page, a[0]["bbox"])
    replace_block(page, a + b, [[("Consideration", True), (": Thrown object, Pedestrian...", False)]], size, box=bx)
    l = find(page, lambda t: t.startswith("Consideration: Documentary"))
    replace_block(page, l, [[("Consideration", True), (": Daylight, dusk, night, weather...", False)]], size,
                  box=box_of(page, l[0]["bbox"]))
    l = find(page, lambda t: t.startswith("Please describe a pothole"))
    bx = box_of(page, l[0]["bbox"])
    opt = fit([[("Describe a thrown object seen by a highway camera.", False)],
               [("Describe a thrown object from a highway camera.", False)],
               [("A thrown object seen by a highway camera.", False)]], size, bx.width - 16)
    replace_block(page, l, [opt], size, box=bx)
    # knowledge sources: the knowledge base holds no technical manual (a research report, the dataset papers, author notes)
    for l in find(page, lambda t: t == "(1) Official Technical Manuals"):
        sz = l["spans"][0]["size"]
        erase(page, [l["bbox"]])
        put(page, l["bbox"].x0, l["spans"][0]["origin"][1], [("(1) Author-written Notes", False)], sz)
        LOG.append({"op": "text", "old": ["(1) Official Technical Manuals"], "new": ["(1) Author-written Notes"], "size": sz})
    doc.ez_save(dst)


LSI = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
LSR = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"


def span_at(page, text, x, y, tol=6):
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                if sp["text"].strip() == text and abs(sp["bbox"][0] - x) < tol and abs(sp["bbox"][1] - y) < tol:
                    return sp
    raise SystemExit(f"fig3: label {text!r} near ({x}, {y}) not found")


def attention_labels(page):
    """Panel B: the masked attention takes Q from the queries and K, V from the image features (Mask2Former); panel C:
    the previous attention scores are A^{l-1} (Eq. 4) and the new content queries are those of block l+1."""
    b = [(span_at(page, "Q", 874, 1110), "K"), (span_at(page, "K", 876, 1147), "V"), (span_at(page, "V", 877, 1277), "Q")]
    q, sp, sl = span_at(page, "Q", 1855, 974), span_at(page, "p", 1878, 997), span_at(page, "l", 1879, 973)
    minus, one = span_at(page, "\u2212", 2115, 1409), span_at(page, "1", 2119, 1411)
    erase(page, [x["bbox"] for x, _ in b] + [q["bbox"], sp["bbox"], sl["bbox"], minus["bbox"], one["bbox"]])
    for x, new in b:
        put(page, x["origin"][0], x["origin"][1], [(new, False)], x["size"])
    page.insert_text(q["origin"], "A", fontsize=q["size"], fontname="lsi", fontfile=LSI)
    page.insert_text(sl["origin"], "l", fontsize=sl["size"], fontname="lsi", fontfile=LSI)
    w = fitz.Font(fontfile=LSI).text_length("l", fontsize=sl["size"])
    page.insert_text((sl["origin"][0] + w + 0.6, sl["origin"][1]), "\u22121", fontsize=sl["size"], fontname="lsr", fontfile=LSR)
    page.insert_text(minus["origin"], "+", fontsize=minus["size"], fontname="lsr", fontfile=LSR)
    page.insert_text(one["origin"], "1", fontsize=one["size"], fontname="lsr", fontfile=LSR)
    LOG.append({"op": "text", "old": ["Q (B, from 1/i features)", "K (B)", "V (B, from query features)"],
                "new": ["K", "V", "Q"], "note": "masked attention: Q from queries, K and V from image features"})
    LOG.append({"op": "text", "old": ["Q_p^l (previous attention scores)", "Q_c^{l-1} (new content queries)"],
                "new": ["A^{l-1}", "Q_c^{l+1}"]})


def fig3(src, dst, img, p4="vae"):
    doc = fitz.open(src)
    page = doc[0]
    for tag in ("Prompt1", "Prompt2"):
        head = find(page, lambda t, g=tag: t.startswith(f"{g}: Pothole"))[0]
        y = head["bbox"].y0
        blk = [l for l in lines(page) if y - 2 <= l["bbox"].y0 <= y + 70 and l["bbox"].x1 < 420]
        blk.sort(key=lambda l: l["bbox"].y0)
        bx = box_of(page, head["bbox"])
        replace_block(page, blk, [[(f"{tag}: Thrown object,", False)], [("Pedestrian", False)]], blk[0]["spans"][0]["size"],
                      box=bx)
    for xr, key in ((17, "att_0"), (18, "att_1"), (21, "att_0"), (22, "att_1")):
        if img.get(key):
            replace_xref(page, xr, img[key], gray=True)
    swap_encoders(page)
    attention_labels(page)
    if p4 == "vae":
        l = find(page, lambda t: t == "1/4")[0]
        size = 17.0
        txt = "(+ VAE decoder)"
        c = (l["bbox"].x0 + l["bbox"].x1) / 2
        put(page, c - width([(txt, False)], size) / 2, l["bbox"].y0 - 5, [(txt, False)], size)
        LOG.append({"op": "text_add", "new": txt, "near": "1/4", "size": size})
    doc.ez_save(dst)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    img = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
    p4 = img.pop("p4", "vae")
    dst.mkdir(parents=True, exist_ok=True)
    for name, fn in (("fig1.pdf", fig1), ("fig2.pdf", fig2), ("fig3.pdf", fig3)):
        LOG.append({"file": name})
        if name == "fig3.pdf":
            fn(str(src / name), str(dst / name), img, p4)
        else:
            fn(str(src / name), str(dst / name), img)
    (dst / "figure_edits_v3.json").write_text(json.dumps(LOG, indent=1))
    print(f"{sum(1 for x in LOG if x.get('op'))} edits -> {dst}")
