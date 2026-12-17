"""Surgical, provenance-logged edits of the V4 architecture figures for the R1 revision.

fig1: delete every object outside the CropBox (the PowerPoint canvas carried an unrelated figure
      off-page), make MediaBox = CropBox, rename the prompt pipeline (ChatGPT5-Road -> RoadPrompt)
      and remove the vendor logos.
fig2: ChatGPT5 -> LLM, ChatGPT5-Road -> RoadPrompt, logos removed, knowledge-source list made
      to match the knowledge base actually used (prompts/kb.json).
fig3: pixel-decoder strides relabelled to the implemented 1/32, 1/16, 1/8 (round robin) and 1/4 (HRCA).
Text is set in Carlito (metric-compatible with the Calibri used by the originals) at the original
size, colour and baseline.
Usage: python tools/fix_figures.py <src_dir> <dst_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf as fitz

CAR = "/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf"
FONT = fitz.Font(fontfile=CAR)
LOG = []


def spans(page, pred):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if pred(s["text"]):
                    out.append((s, l["dir"]))
    return out


def box_of(page, r):
    boxes = [d for d in page.get_drawings() if d.get("fill") is not None and fitz.Rect(d["rect"]).contains(r)]
    return fitz.Rect(min(boxes, key=lambda d: fitz.Rect(d["rect"]).get_area())["rect"]) if boxes else None


def color(c):
    return ((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255


def strip_outside_crop(doc):
    page = doc[0]
    raw = doc.xref_get_key(page.xref, "CropBox")[1]
    crop = fitz.Rect(page.cropbox)                 # top-left coordinates within the MediaBox
    media = fitz.Rect(page.mediabox)
    page.set_cropbox(media)
    W, H = media.width, media.height
    bands = [fitz.Rect(0, 0, W, crop.y0), fitz.Rect(0, crop.y1, W, H),
             fitz.Rect(0, crop.y0, crop.x0, crop.y1), fitz.Rect(crop.x1, crop.y0, W, crop.y1)]
    n_txt = sum(len(page.get_text("text", clip=b).strip()) for b in bands)
    n_img = sum(1 for i in page.get_image_info() if not crop.intersects(fitz.Rect(i["bbox"])))
    for b in bands:
        if not b.is_empty:
            page.add_redact_annot(b, fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)
    for key in ("MediaBox", "CropBox", "TrimBox", "BleedBox", "ArtBox"):
        doc.xref_set_key(page.xref, key, raw)
    LOG.append({"op": "strip_outside_crop", "box": raw, "removed_text_chars": n_txt, "removed_images": n_img})


def replace_label(page, s, ldir, new, box=None, drop_images_in_box=False):
    r = fitz.Rect(s["bbox"])
    page.add_redact_annot(r, fill=False)
    if drop_images_in_box and box is not None:
        for i in page.get_image_info():
            if box.contains(fitz.Rect(i["bbox"])):
                page.add_redact_annot(fitz.Rect(i["bbox"]), fill=False)
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)
    size, col, (ox, oy) = s["size"], color(s["color"]), s["origin"]
    L = FONT.text_length(new, fontsize=size)
    vertical = abs(ldir[1]) > 0.5
    if box is not None and vertical:               # text runs bottom -> top
        oy = box.y0 + (box.height + L) / 2
    elif box is not None:
        ox = box.x0 + (box.width - L) / 2
    page.insert_text((ox, oy), new, fontsize=size, fontname="carlito", fontfile=CAR, color=col,
                     rotate=90 if vertical else 0)
    LOG.append({"op": "replace", "old": s["text"], "new": new, "size": round(size, 1), "at": [round(ox, 1), round(oy, 1)]})


def fix_fig1(src, dst):
    doc = fitz.open(src)
    strip_outside_crop(doc)
    doc.save(dst, garbage=4, deflate=True)
    doc = fitz.open(dst)
    page = doc[0]
    for s, ldir in spans(page, lambda t: "ChatGPT5-Road" in t):
        replace_label(page, s, ldir, "RoadPrompt", box_of(page, fitz.Rect(s["bbox"])), drop_images_in_box=True)
    doc.ez_save(dst + ".tmp")
    doc.close()
    Path(dst + ".tmp").replace(dst)


def fix_fig2(src, dst):
    doc = fitz.open(src)
    strip_outside_crop(doc)
    doc.ez_save(dst + ".s.pdf")
    doc.close()
    doc = fitz.open(dst + ".s.pdf")
    page = doc[0]
    for old, new in (("ChatGPT5-Road", "RoadPrompt"), ("ChatGPT5", "LLM")):
        for s, ldir in spans(page, lambda t, o=old: t.strip() == o):
            replace_label(page, s, ldir, new, box_of(page, fitz.Rect(s["bbox"])), drop_images_in_box=True)
    kb = {"(1) Book": "(1) Official Technical Manuals", "(2) Academic Papers": "(2) Academic Papers",
          "(3) Official Technical Manuals": "(3) Research Reports", "(4) News Articles and Reports": "(4) Dataset Documentation"}
    for s, ldir in spans(page, lambda t: t.strip() in kb):
        replace_label(page, s, ldir, kb[s["text"].strip()])
    doc.ez_save(dst)
    Path(dst + ".s.pdf").unlink()


def fix_fig3(src, dst):
    doc = fitz.open(src)
    strip_outside_crop(doc)
    doc.ez_save(dst + ".s.pdf")
    doc.close()
    doc = fitz.open(dst + ".s.pdf")
    page = doc[0]
    m = {"1/128": "1/32", "1/64": "1/16", "1/32": "1/8", "1/16": "1/4"}
    found = spans(page, lambda t: t.strip() in m)  # positions taken before any edit
    for s, ldir in found:
        replace_label(page, s, ldir, m[s["text"].strip()])
    doc.ez_save(dst)
    Path(dst + ".s.pdf").unlink()


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for name, fn in (("fig1.pdf", fix_fig1), ("fig2.pdf", fix_fig2), ("fig3.pdf", fix_fig3)):
        LOG.append({"file": name})
        fn(str(src / name), str(dst / name))
    (dst / "figure_edits.json").write_text(json.dumps(LOG, indent=1))
    print(json.dumps(LOG, indent=1))
