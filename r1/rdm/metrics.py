"""Segmentation metrics used throughout the revision.

Mask quality (label branches): pooled IoU and Dice over all test pixels, boundary F-score
(BF, tolerance 2 px, mean over images; Csurka et al. 2013).
Downstream (segmenters): pixel accuracy PA, F1 and IoU of the anomaly class (pooled), and
pixel-level average precision AP from the predicted probabilities.
95% CIs: percentile bootstrap over test images (1,000 resamples, seed 0).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def boundary(m: np.ndarray) -> np.ndarray:
    m = m.astype(bool)
    if not m.any():
        return m
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3)), border_value=0)


def bf_score(pred: np.ndarray, gt: np.ndarray, tol: int = 2) -> float:
    bp, bg = boundary(pred), boundary(gt)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    dg = ndimage.distance_transform_edt(~bg)
    dp = ndimage.distance_transform_edt(~bp)
    prec = (dg[bp] <= tol).mean()
    rec = (dp[bg] <= tol).mean()
    return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))


class MaskStats:
    """Accumulates per-image TP/FP/FN/TN and BF for pooled metrics with bootstrap CIs; with human boxes, also
    box-level matches (connected components of the predicted mask vs. annotated boxes, IoU >= 0.5)."""

    def __init__(self):
        self.rows = []

    def add(self, pred: np.ndarray, gt: np.ndarray, prob: np.ndarray | None = None, name: str = "", boxes=None):
        p, g = pred.astype(bool), gt.astype(bool)
        tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum()); tn = int((~p & ~g).sum())
        r = {"id": name, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "bf": bf_score(p, g)}
        if boxes is not None:
            r["btp"], r["bfp"], r["bfn"] = box_match(p, boxes)
        if prob is not None:
            h_pos, _ = np.histogram(prob[g], bins=1000, range=(0, 1))
            h_neg, _ = np.histogram(prob[~g], bins=1000, range=(0, 1))
            r["hpos"], r["hneg"] = h_pos.astype(np.int64), h_neg.astype(np.int64)
        self.rows.append(r)

    @staticmethod
    def _agg(rows):
        tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows); tn = sum(r["tn"] for r in rows)
        out = {
            "iou": 100.0 * tp / max(1, tp + fp + fn),
            "dice": 100.0 * 2 * tp / max(1, 2 * tp + fp + fn),
            "f1": 100.0 * 2 * tp / max(1, 2 * tp + fp + fn),
            "pa": 100.0 * (tp + tn) / max(1, tp + fp + fn + tn),
            "precision": 100.0 * tp / max(1, tp + fp),
            "recall": 100.0 * tp / max(1, tp + fn),
            "bf": 100.0 * float(np.mean([r["bf"] for r in rows])),
            "miou_img": 100.0 * float(np.mean([r["tp"] / max(1, r["tp"] + r["fp"] + r["fn"]) for r in rows])),
        }
        if "hpos" in rows[0]:
            hp = np.sum([r["hpos"] for r in rows], 0)[::-1].cumsum()
            hn = np.sum([r["hneg"] for r in rows], 0)[::-1].cumsum()
            prec = hp / np.maximum(1, hp + hn)
            rec = hp / max(1, hp[-1])
            out["ap"] = 100.0 * float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))
        if "btp" in rows[0]:
            btp = sum(r["btp"] for r in rows); bfp = sum(r["bfp"] for r in rows); bfn = sum(r["bfn"] for r in rows)
            out["box_p"] = 100.0 * btp / max(1, btp + bfp)
            out["box_r"] = 100.0 * btp / max(1, btp + bfn)
            out["box_f1"] = 100.0 * 2 * btp / max(1, 2 * btp + bfp + bfn)
        return out

    def summary(self, boot: int = 1000, seed: int = 0):
        s = self._agg(self.rows)
        rng = np.random.default_rng(seed)
        n = len(self.rows)
        keys = [k for k in s]
        bs = {k: [] for k in keys}
        for _ in range(boot):
            idx = rng.integers(0, n, n)
            a = self._agg([self.rows[i] for i in idx])
            for k in keys:
                bs[k].append(a[k])
        s["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
        s["n_images"] = n
        return s

    def per_image(self):
        return [{"id": r["id"], "iou": r["tp"] / max(1, r["tp"] + r["fp"] + r["fn"]), "bf": r["bf"],
                 "tp": r["tp"], "fp": r["fp"], "fn": r["fn"],
                 **({"btp": r["btp"], "bfp": r["bfp"], "bfn": r["bfn"]} if "btp" in r else {})} for r in self.rows]


def box_match(pred: np.ndarray, boxes, iou_thr: float = 0.5, min_px: int = 4):
    """Greedy one-to-one matching of the boxes of the predicted mask's connected components (>= min_px
    pixels) with the annotated boxes [x1, y1, x2, y2] (same pixel grid) at IoU >= iou_thr: (TP, FP, FN)."""
    lab, n = ndimage.label(pred)
    comps = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or (lab[sl] == k).sum() < min_px:
            continue
        comps.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    used, tp = set(), 0
    for g in boxes:
        best, bi = 0.0, None
        for i, c in enumerate(comps):
            if i in used:
                continue
            iw = max(0.0, min(g[2], c[2]) - max(g[0], c[0]))
            ih = max(0.0, min(g[3], c[3]) - max(g[1], c[1]))
            inter = iw * ih
            u = (g[2] - g[0]) * (g[3] - g[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
            v = inter / u if u > 0 else 0.0
            if v > best:
                best, bi = v, i
        if bi is not None and best >= iou_thr:
            used.add(bi)
            tp += 1
    return tp, len(comps) - len(used), len(boxes) - tp
