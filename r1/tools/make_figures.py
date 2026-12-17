"""Result figures of the R1 revision, drawn only from the results branch and the aggregated facts.

usage: python tools/make_figures.py RESULTS_DIR AGG_DIR OUT_DIR
fig6.pdf  predictions of every label branch on held-out real test images (Figure 6 of the revised manuscript;
          scores in Table 9);
          the first saved held-out test image of each category.
figS_pairs.pdf  first two generated image-mask pairs of each category at each routed resolution.
figS_settings.pdf  (a) KID and (b) downstream IoU of both backbone families across resolutions, (c) prompt conditions,
          (d) sampling steps.
figS_adapter.pdf  domain adapter: the same prompts and seeds with the frozen backbones and with the adapters, and real frames.
Images are never selected by hand: the first saved items of each set are shown.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

for f in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False})
CATS = ["thrown", "pedestrian"]
CAT = {"thrown": "Thrown object", "pedestrian": "Pedestrian"}
BR = [("road_base", "Road-Decoder base", "#c6dbef"), ("road_dfpq", "+ DFPQ", "#6baed6"), ("road_hrca", "+ HRCA", "#4292c6"),
      ("road_full", "+ DFPQ + HRCA", "#08519c"), ("datasetdm", "DatasetDM-style", "#fdae6b"), ("firedm", "FireDM-style", "#e6550d"),
      ("diffumask", "DiffuMask-style", "#bdbdbd")]
W = 6.85  # inches, full text width


def overlay(img, mask, color=(220, 30, 30), alpha=0.45):
    a = np.asarray(img.convert("RGB")).astype(float)
    m = np.asarray(mask.convert("L").resize(img.size, Image.NEAREST)) > 127
    out = a.copy()
    out[m] = (1 - alpha) * a[m] + alpha * np.array(color)
    # contour
    e = m ^ np.pad(m, 1, mode="edge")[2:, 1:-1] | m ^ np.pad(m, 1, mode="edge")[1:-1, 2:]
    out[e] = color
    return out.astype(np.uint8)


def panel(ax, label):
    ax.text(-0.02, 1.04, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")


def fig4(res: Path, F: dict, out: Path):
    """Predictions of the label branches on held-out real test images (Table tab:decoder gives the scores)."""
    cols = [("img", "Image"), ("gt", "Reference"), ("road_base", "Base"), ("road_full", "Full"), ("datasetdm", "DatasetDM-style"),
            ("firedm", "FireDM-style"), ("diffumask", "DiffuMask-style")]
    fig, axes = tile_grid(len(CATS), len(cols), top=0.90)
    for r, c in enumerate(CATS):
        q = res / "qual_real" / "sd21b_512" / c
        ids = sorted(p.name[:-8] for p in q.glob("*_img.jpg")) if q.exists() else []
        sid = ids[0] if ids else None
        for j, (key, name) in enumerate(cols):
            ax = axes[r, j]
            if sid is None:
                empty_tile(ax, f"fig6:{c}:{key}")
            else:
                img = Image.open(q / f"{sid}_img.jpg")
                if key == "img":
                    ax.imshow(img)
                elif key == "gt":
                    ax.imshow(overlay(img, Image.open(q / f"{sid}_gt.png"), (40, 170, 60)))
                else:
                    mp = q / f"{key}_s0" / f"{sid}.png"
                    if mp.exists():
                        ax.imshow(overlay(img, Image.open(mp)))
                    else:
                        empty_tile(ax, f"fig6:{c}:{key}")
            if r == 0:
                ax.set_title(name, fontsize=6.5, pad=2)
            if j == 0:
                ax.set_ylabel(CAT[c], fontsize=7)
    fig.savefig(out / "fig6.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "fig6.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def tile_grid(nrows, ncols, left=0.035, right=0.998, top=0.93, bottom=0.004, wspace=0.03, hspace=0.04):
    """Figure of nrows x ncols square image tiles whose height follows from the width, so no empty band is left
    between the rows; returns (fig, axes)."""
    tile = W * (right - left) / (ncols + (ncols - 1) * wspace)
    h = (nrows * tile + (nrows - 1) * hspace * tile) / (top - bottom)
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, h), squeeze=False)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    return fig, axes


MISSING = []    # tiles whose images are not in the results yet; written to OUT/missing_tiles.json (the final build refuses them)


def empty_tile(ax, what):
    """A tile whose source images are not available yet: left blank (light gray) and recorded, never labelled."""
    ax.set_facecolor("#f0f0f0")
    MISSING.append(what)


MIN_FG = 2e-4   # as in fig_images.py: a shown example must contain the anomaly (Road-Decoder mask >= 0.02 % of the pixels)


def shown_ids(q: Path, n=2, dec="road_full_s0"):
    """The n exported images (the first twelve of a set) with the largest Road-Decoder masks, i.e. where the anomaly is
    most visible; ties keep the generation order. The rule is fixed and applied to every set, so no image is chosen by
    hand, and every metric of the paper uses all images of the set."""
    ids = sorted((p.name.split("_")[0] for p in q.glob("*_img.jpg")), key=int) if q.exists() else []
    area = {i: float((np.asarray(Image.open(q / dec / f"{i}_mask.png").convert("L")) > 127).mean())
            if (q / dec / f"{i}_mask.png").exists() else 0.0 for i in ids}
    return sorted(ids, key=lambda i: (-(area[i] if area[i] >= MIN_FG else 0.0), int(i)))[:n]


def fig5(res: Path, out: Path):
    cells = [("sd21b", 512), ("sd21v", 768), ("sdxl", 1024)]
    fig, axes = tile_grid(len(CATS), 6, top=0.90)
    for r, c in enumerate(CATS):
        for k, (bb, rs) in enumerate(cells):
            q = res / "qual" / f"{bb}_{rs}" / c / "full"
            ids = shown_ids(q)
            for t in range(2):
                ax = axes[r, 2 * k + t]
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if t < len(ids):
                    i = ids[t]
                    img = Image.open(q / f"{i}_img.jpg")
                    mp = q / "road_full_s0" / f"{i}_mask.png"
                    ax.imshow(overlay(img, Image.open(mp)) if mp.exists() else img)
                else:
                    empty_tile(ax, f"figS_pairs:{c}:{bb}_{rs}:{t}")
                if r == 0 and t == 0:
                    ax.set_title(f"${rs}^2$ ({'SD 2.1-base' if bb == 'sd21b' else 'SD 2.1' if bb == 'sd21v' else 'SDXL 1.0'})", fontsize=7,
                                 loc="left", pad=2)
                if k == 0 and t == 0:
                    ax.set_ylabel(CAT[c], fontsize=7)
    fig.savefig(out / "figS_pairs.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(out / "figS_pairs.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig7(res: Path, out: Path):
    """Domain adapter: two images of each routed set with the frozen backbone (upper row) and with the adapter (lower
    row), same prompts and seeds (the indices chosen by shown_ids on the adapter set); right column: real test frames."""
    cells = [("sd21b", 512), ("sd21v", 768), ("sdxl", 1024)]
    ncol = 2 * len(cells) + 1
    fig, axes = tile_grid(2 * len(CATS), ncol, left=0.05, top=0.95)
    for ci, c in enumerate(CATS):
        real = res / "qual_real" / "sd21b_512" / c
        rids = sorted(p.name[:-8] for p in real.glob("*_img.jpg")) if real.exists() else []
        for vi, (tag, vname) in enumerate((("full_noad", "frozen"), ("full", "adapter"))):
            r = 2 * ci + vi
            for k, (bb, rs) in enumerate(cells):
                q = res / "qual" / f"{bb}_{rs}" / c / tag
                ids = shown_ids(res / "qual" / f"{bb}_{rs}" / c / "full")
                for t in range(2):
                    ax = axes[r, 2 * k + t]
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    if t < len(ids) and (q / f"{ids[t]}_img.jpg").exists():
                        ax.imshow(Image.open(q / f"{ids[t]}_img.jpg"))
                    else:
                        empty_tile(ax, f"figS_adapter:{c}:{tag}:{bb}_{rs}:{t}")
                    if r == 0 and t == 0:
                        ax.set_title(f"${rs}^2$ ({'SD 2.1-base' if bb == 'sd21b' else 'SD 2.1' if bb == 'sd21v' else 'SDXL 1.0'})",
                                     fontsize=7, loc="left", pad=2)
                    if k == 0 and t == 0:
                        ax.set_ylabel(f"{CAT[c]}\n{vname}", fontsize=6.5)
            ax = axes[r, ncol - 1]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if vi < len(rids):
                ax.imshow(Image.open(real / f"{rids[vi]}_img.jpg"))
            if r == 0:
                ax.set_title("Real test frame", fontsize=7, pad=2)
    fig.savefig(out / "figS_adapter.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(out / "figS_adapter.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig6(F: dict, out: Path):
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.9), gridspec_kw={"wspace": 0.42})
    fam = {"SD 2.1": [("sd21b", 512), ("sd21v", 768), ("sd21v", 1024)], "SDXL 1.0": [("sdxl", 512), ("sdxl", 768), ("sdxl", 1024)]}
    routed = {("sd21b", 512), ("sd21v", 768), ("sdxl", 1024)}
    sty = {"SD 2.1": ("#2b8cbe", "o"), "SDXL 1.0": ("#e34a33", "s")}
    for a, (key, lab) in enumerate((("kid", "KID $\\times$1000"), ("ds", "Downstream IoU (%)"))):
        ax = axes[a]
        for name, cl in fam.items():
            xs = [r for _, r in cl]
            ys = [F.get(f"e2.{b}_{r}.{key}") for b, r in cl]
            ys = [y if y is not None else np.nan for y in ys]
            col, mk = sty[name]
            ax.plot(xs, ys, color=col, marker=mk, ms=3.2, lw=1.0, label=name)
            for (b, r), y in zip(cl, ys):
                if (b, r) in routed and not np.isnan(y):
                    ax.plot([r], [y], marker="*", ms=8, color="#222222", mfc="none", mew=0.7)
        ax.set_xticks([512, 768, 1024], ["512", "768", "1024"])
        ax.set_xlabel("Resolution (px)")
        ax.set_ylabel(lab)
        ax.grid(lw=0.3, alpha=0.5)
        panel(ax, "ab"[a])
        if a == 0:
            ax.plot([], [], marker="*", ls="none", ms=7, color="#222222", mfc="none", mew=0.7, label="routed")
            ax.legend(frameon=False, loc="best", handlelength=1.4)
    ax = axes[2]
    conds = [("brief", "Brief"), ("llm", "LLM"), ("llm_schema", "+Schema"), ("llm_know", "+Knowl."), ("full", "Full")]
    for j, c in enumerate(CATS):
        ys = [F.get(f"e3.{c}.{k}.iou") for k, _ in conds]
        ax.plot(range(len(conds)), [y if y is not None else np.nan for y in ys], marker="o", ms=2.8, lw=0.9,
                color=["#31a354", "#756bb1", "#de2d26"][j], label=CAT[c])
    ax.set_xticks(range(len(conds)), [n for _, n in conds], rotation=35, ha="right")
    ax.set_ylabel("Downstream IoU (%)")
    ax.grid(lw=0.3, alpha=0.5)
    ax.legend(frameon=False, loc="best", handlelength=1.4)
    panel(ax, "c")
    ax = axes[3]
    ks = [20, 40, 60, 100]
    ys = [F.get(f"steps.{k}.kid") for k in ks]
    es = [F.get(f"steps.{k}.kidsd") or 0 for k in ks]
    ax.errorbar(ks, [y if y is not None else np.nan for y in ys], yerr=es, color="#2b8cbe", marker="o", ms=3, lw=1.0, capsize=1.5, elinewidth=0.5)
    ax.set_xticks(ks)
    ax.set_xlabel("Sampling steps $K$")
    ax.set_ylabel("KID $\\times$1000 (thrown objects)")
    ax.grid(lw=0.3, alpha=0.5)
    panel(ax, "d")
    fig.savefig(out / "figS_settings.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "figS_settings.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    res, agg, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    F = json.loads((agg / "facts.json").read_text())
    fig4(res, F, out)
    fig5(res, out)
    fig6(F, out)
    fig7(res, out)
    (out / "missing_tiles.json").write_text(json.dumps(MISSING, indent=1))
    print("figures written to", out, f"({len(MISSING)} tiles missing)" if MISSING else "(complete)")
