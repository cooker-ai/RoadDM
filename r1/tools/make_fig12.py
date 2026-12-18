#!/usr/bin/env python3
"""Figure 12 of the revised manuscript: statistics of the controlled evaluation (Section 5.6).

Drawn only from the released per-run results (results/decoders/.../*_per_image.json) and the aggregated facts
(aggregated/facts.json), at the printed width of the manuscript (single column, 344 pt), so that no label is scaled.
usage: python tools/make_fig12.py results aggregated/facts.json fig12.pdf   (from r1/)
  (a) per-image IoU of the label branches on the held-out real test frames (three seeds pooled)
  (b) mask quality (IoU, BF, F1box) of the Road-Decoder and the alternative label branches
  (c) downstream IoU with real, generated, and mixed training images (mean +- s.d. over three seeds)
  (d) downstream IoU for the five prompt conditions of ChatGPT5-Road (mean +- s.d.)
  (e) KID x1000 versus the number of sampling steps (s.d. over the KID subsets) and sampling time per image
  (f) mask quality of the full decoder versus the tap timestep (thrown objects, mean +- s.d.)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for f in ("/mnt/c/Windows/Fonts/arial.ttf", "/mnt/c/Windows/Fonts/arialbd.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6, "pdf.fonttype": 42, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2})
W = 344.0 / 72          # printed text width (inches)
CATS = ["thrown", "pedestrian"]
CAT = {"thrown": "Thrown object", "pedestrian": "Pedestrian"}
CCOL = {"thrown": "#2b6fa8", "pedestrian": "#d9622b"}
BR = [("road_base", "Base"), ("road_dfpq", "+DFPQ"), ("road_hrca", "+HRCA"), ("road_full", "Full"),
      ("firedm", "FireDM-s."), ("datasetdm", "DatasetDM-s."), ("diffumask", "DiffuMask-s.")]


def label(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def per_image(res, cat, br):
    vals = []
    for s in range(3):
        p = res / "decoders" / "sd21b_512" / cat / f"{br}_s{s}_per_image.json"
        if p.exists():
            vals += [100.0 * r["iou"] for r in json.loads(p.read_text())]
    return np.array(vals)


def main(res, facts, out):
    F = json.loads(Path(facts).read_text())
    g = lambda k: F[k]
    fig = plt.figure(figsize=(W, 4.25))
    gs = fig.add_gridspec(3, 100, height_ratios=[1.25, 1.0, 0.9], hspace=0.74, left=0.085, right=0.975, top=0.95, bottom=0.085)

    # (a) violins of per-image IoU
    ax = fig.add_subplot(gs[0, 0:57])
    for j, cat in enumerate(CATS):
        pos = [i + (-0.19 if j == 0 else 0.19) for i in range(len(BR))]
        data = [per_image(res, cat, b) for b, _ in BR]
        vp = ax.violinplot(data, positions=pos, widths=0.36, showextrema=False, bw_method=0.25)
        for body in vp["bodies"]:
            body.set_facecolor(CCOL[cat]); body.set_edgecolor(CCOL[cat]); body.set_alpha(0.55); body.set_linewidth(0.4)
        ax.scatter(pos, [d.mean() for d in data], s=5, color="white", edgecolor="black", linewidth=0.4, zorder=3)
        ax.plot([], [], color=CCOL[cat], lw=4, alpha=0.6, label=CAT[cat])
    ax.set_xticks(range(len(BR)), [n for _, n in BR], rotation=30, ha="right")
    ax.set_ylabel("Per-image IoU (%)")
    ax.set_ylim(-3, 100)
    ax.axvline(3.5, color="#999999", lw=0.4, ls=":")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=2, handlelength=1.2, borderaxespad=0.0, columnspacing=0.8)
    label(ax, "(a)", x=-0.15)

    # (b) radar of mask quality
    ax = fig.add_subplot(gs[0, 67:97], projection="polar")
    axes_lab = ["IoU", "BF", "F1$_{box}$"]
    keys = [(c, m) for c in CATS for m in ("iou", "bf", "box_f1")]
    ang = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)
    for b, name, col in (("road_full", "Road-Decoder", "#08519c"), ("firedm", "FireDM-s.", "#e6550d"),
                         ("datasetdm", "DatasetDM-s.", "#fdae6b"), ("diffumask", "DiffuMask-s.", "#969696")):
        v = [g(f"mask.{c}.{b}.{m}") for c, m in keys]
        ax.plot(np.r_[ang, ang[:1]], np.r_[v, v[:1]], color=col, lw=0.9, label=name)
        ax.fill(np.r_[ang, ang[:1]], np.r_[v, v[:1]], color=col, alpha=0.08)
    ax.set_xticks(ang, [("T " if c == "thrown" else "P ") + axes_lab[i % 3] for i, (c, m) in enumerate(keys)])
    ax.tick_params(axis="x", pad=-2)
    ax.set_ylim(0, 80); ax.set_yticks([20, 40, 60, 80], ["20", "40", "60", "80"], fontsize=5, color="#666666")
    ax.set_rlabel_position(150)
    ax.grid(lw=0.3, alpha=0.6)
    ax.spines["polar"].set_linewidth(0.4)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, handlelength=1.0, fontsize=5.5, labelspacing=0.2, columnspacing=0.6)
    label(ax, "(b)", x=-0.36, y=1.0)

    # (c) downstream utility
    ax = fig.add_subplot(gs[1, 0:59])
    sets = [("R300", "R"), ("S512", "S$_{512}$"), ("S768", "S$_{768}$"), ("S1024", "S$_{1024}$"), ("S900", "S$_{900}$"),
            ("R300+S512", "R+S$_{512}$"), ("R300+S768", "R+S$_{768}$"), ("R300+S1024", "R+S$_{1024}$"), ("R300+S900", "R+S$_{900}$")]
    x = np.arange(len(sets))
    for j, cat in enumerate(CATS):
        m = [g(f"e0.{cat}.{k}.iou") for k, _ in sets]
        s = [g(f"e0.{cat}.{k}.iou.sd") for k, _ in sets]
        ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=s, color=CCOL[cat], alpha=0.85, label=CAT[cat],
               error_kw=dict(lw=0.5, capsize=1.2, capthick=0.5))
        ax.axhline(m[0], color=CCOL[cat], lw=0.5, ls="--", alpha=0.8)
    ax.set_xticks(x, [n for _, n in sets], rotation=30, ha="right")
    ax.set_ylabel("Downstream IoU (%)")
    ax.axvline(0.5, color="#999999", lw=0.4, ls=":"); ax.axvline(4.5, color="#999999", lw=0.4, ls=":")
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.0, borderaxespad=0.0, columnspacing=0.8)
    ax.set_ylim(0, 66)
    label(ax, "(c)", x=-0.15)

    # (d) prompt components
    ax = fig.add_subplot(gs[1, 69:100])
    conds = [("brief", "Brief"), ("llm", "LLM"), ("llm_schema", "+Schema"), ("llm_know", "+Knowl."), ("full", "Full")]
    x = np.arange(len(conds))
    for j, cat in enumerate(CATS):
        m = [g(f"e3.{cat}.{k}.iou") for k, _ in conds]
        s = [g(f"e3.{cat}.{k}.iou.sd") for k, _ in conds]
        ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=s, color=CCOL[cat], alpha=0.85, error_kw=dict(lw=0.5, capsize=1.2, capthick=0.5))
    ax.set_xticks(x, [n for _, n in conds], rotation=30, ha="right")
    ax.set_ylabel("Downstream IoU (%)")
    ax.set_ylim(0, 22)
    label(ax, "(d)", x=-0.33)

    # (e) sampling steps
    ax = fig.add_subplot(gs[2, 0:40])
    ks = [20, 40, 60, 100]
    ax.errorbar(ks, [g(f"steps.{k}.kid") for k in ks], yerr=[g(f"steps.{k}.kidsd") for k in ks], color=CCOL["thrown"],
                marker="o", ms=2.6, lw=0.9, capsize=1.5, elinewidth=0.5, label="KID")
    ax.set_xticks(ks); ax.set_xlabel("Sampling steps $K$"); ax.set_ylabel("KID$\\times$1000")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
    ax2.plot(ks, [g(f"steps.{k}.sec") for k in ks], color="#555555", marker="s", ms=2.2, lw=0.8, ls="--", label="Time")
    ax2.set_ylabel("Time per image (s)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", ncol=2, handlelength=1.4, borderaxespad=0.0)
    ax.set_ylim(40, 66); ax2.set_ylim(0, 7)
    label(ax, "(e)", x=-0.2)

    # (f) tap timestep
    ax = fig.add_subplot(gs[2, 59:100])
    ts = [1, 100, 300]
    for mkey, name, col, mk in (("iou", "IoU", "#08519c", "o"), ("bf", "BF", "#31a354", "s"), ("ap", "AP", "#756bb1", "^")):
        ax.errorbar(ts, [g(f"ttap.{t}.{mkey}") for t in ts], yerr=[g(f"ttap.{t}.{mkey}.sd") for t in ts], color=col, marker=mk,
                    ms=2.6, lw=0.9, capsize=1.5, elinewidth=0.5, label=name)
    ax.set_xticks(ts); ax.set_xlabel("Tap timestep $t_{\\mathrm{tap}}$"); ax.set_ylabel("Mask quality (%)")
    ax.set_ylim(35, 92)
    ax.legend(frameon=False, loc="lower left", ncol=3, handlelength=1.4, borderaxespad=0.1, columnspacing=0.8)
    label(ax, "(f)", x=-0.2)

    fig.savefig(out)
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=300)
    print("written", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
