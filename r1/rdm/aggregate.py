"""Aggregate the result JSONs of the R1 runs into the manuscript tables, facts and CSVs.

Usage: python -m rdm.aggregate RESULTS_DIR OUT_DIR [PROMPTS_DIR]
Writes OUT_DIR/tables/tab_*.tex (complete table environments), OUT_DIR/facts.json, OUT_DIR/facts.tex
(\\factdef{key}{value} for \\fact{key} in the manuscript) and OUT_DIR/csv/*.csv.
Only RESULTS_DIR/{data,decoders,downstream,fidelity,gen,labels,agreement,cost} are read; the smoke
test (RESULTS_DIR/smoke) is never used. A cell without a measured value is printed as "--".
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

CATS = ["thrown", "pedestrian"]           # gantry / ITS highway surveillance cameras
CAT_NAME = {"thrown": "Thrown object", "pedestrian": "Pedestrian"}
DATASET = {"thrown": "RAOD \\citep{xu2024raod}", "pedestrian": "TUMTraf-Accid3nD \\citep{zimmer2025accid3nd}"}
SPLIT_RULE = {"thrown": "official, by video", "pedestrian": "by sequence"}
MASK_SRC = {"thrown": "SAM on boxes", "pedestrian": "polygons"}
CAMERA = {"thrown": "highway ITS CCTV", "pedestrian": "motorway gantry"}
ROUTED = [("sd21b", 512), ("sd21v", 768), ("sdxl", 1024)]
CELLS = [("sd21b", 512), ("sdxl", 512), ("sd21v", 768), ("sdxl", 768), ("sd21v", 1024), ("sdxl", 1024)]
BB_NAME = {"sd21b": "SD 2.1-base", "sd21v": "SD 2.1", "sdxl": "SDXL 1.0"}
VARIANTS = [("road_base", "", ""), ("road_dfpq", "\\checkmark", ""), ("road_hrca", "", "\\checkmark"),
            ("road_full", "\\checkmark", "\\checkmark")]
BRANCHES = [("diffumask", "DiffuMask-style"), ("datasetdm", "DatasetDM-style"), ("firedm", "FireDM-style"),
            ("road_full", "Road-Decoder (RoadDM)")]
CONDS = [("brief", "Brief request", "", "", ""), ("llm", "LLM rewrite", "\\checkmark", "", ""),
         ("llm_schema", "LLM + schema", "\\checkmark", "\\checkmark", ""), ("llm_know", "LLM + knowledge", "\\checkmark", "", "\\checkmark"),
         ("full", "RoadPrompt (full)", "\\checkmark", "\\checkmark", "\\checkmark")]
E0 = [("R300", "300 real", "--"), ("S512", "300 synthetic", "$512^2$"), ("S768", "300 synthetic", "$768^2$"),
      ("S1024", "300 synthetic", "$1024^2$"), ("S900", "900 synthetic", "all three"), ("R300+S512", "300 real + 300 synthetic", "$512^2$"),
      ("R300+S768", "300 real + 300 synthetic", "$768^2$"), ("R300+S1024", "300 real + 300 synthetic", "$1024^2$"),
      ("R300+S900", "300 real + 900 synthetic", "all three")]
DS_RES = 768        # downstream protocol (validation pilot); runs at other sizes or on other splits never enter the tables
NSEEDS = 3          # a table cell needs all seeds; incomplete cells print "--"
TABLE_FONT = "\\singlespacing\n\\fontsize{8}{9.6}\\selectfont\n"


def load(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def ms(vals):
    v = [float(x) for x in vals if x is not None]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def cell(m, s=None, n=1, nd=2, bold=False):
    if m is None:
        return "--"
    t = f"{m:.{nd}f}" + (f"$\\pm${s:.{nd}f}" if (s is not None and n > 1) else "")
    return f"\\textbf{{{t}}}" if bold else t


def group_of(cat, sid):
    """Unit of the bootstrap and of the split counts: the RAOD video, or a 10-s block of one camera of a TUMTraf sequence."""
    if cat == "thrown":
        return sid.rsplit("_", 1)[0]
    p = sid.split("_")
    return f"{p[0]}_{p[1]}_{p[2]}_{int(p[3]) // 10}" if len(p) >= 4 and p[3].isdigit() else sid


def sequence_of(cat, sid):
    return sid.rsplit("_", 1)[0] if cat == "thrown" else "_".join(sid.split("_")[:2])


def catmean(vals):
    """Mean over the categories, only when every category has a value."""
    return (None, None, 0) if any(v is None for v in vals) else ms(vals)


def table(label, caption, colspec, header, rows, wide=False, font=TABLE_FONT, sep="3pt"):
    env = "table*" if wide else "table"
    body = "\n".join(r for r in rows if r)
    return (f"\\begin{{{env}}}[!htbp]\n\\centering\n\\caption{{\\rev{{{caption}}}}}\n\\label{{{label}}}\n{font}"
            f"\\setlength{{\\tabcolsep}}{{{sep}}}\n\\revbox{{%\n\\adjustbox{{max width=\\linewidth}}{{%\n\\begin{{tabular}}{{{colspec}}}\n"
            f"\\toprule\n{header}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}}}\n\\end{{{env}}}\n")


class Agg:
    def __init__(self, res: Path, out: Path, prompts: Path):
        self.res, self.out, self.prompts = res, out, prompts
        (out / "tables").mkdir(parents=True, exist_ok=True)
        (out / "csv").mkdir(parents=True, exist_ok=True)
        self.facts, self.fmt = {}, {}
        self.used_sets = set()          # generated sets read by any table (provenance check)

    def fact(self, key, val, nd=2, signed=False):
        self.facts[key] = val
        self.fmt[key] = (nd, signed)

    # ------------------------------------------------------------------ readers
    def dec_runs(self, c, cat, dec, tag=""):
        d = self.res / "decoders" / c / cat
        return [r for r in (load(d / f"{dec}_s{s}{('_' + tag) if tag else ''}.json") for s in (0, 1, 2)) if r]

    def dec(self, c, cat, dec, key, tag=""):
        return ms([r["metrics"].get(key) for r in self.dec_runs(c, cat, dec, tag)])

    def p4_alt(self):
        """Tag of the P4-source ablation runs ('p4up' or 'p4vae'), None if none were run."""
        for t in ("p4up", "p4vae"):
            if any(self.dec_runs("sd21b_512", cat, "road_base", t) for cat in CATS):
                return t
        return None

    def ds_runs(self, cat, name, split="test", res=DS_RES):
        """Downstream runs of one setting at the protocol resolution on one evaluation split (older runs without these
        fields were made under an earlier protocol and are ignored)."""
        d = self.res / "downstream" / cat
        runs = [r for r in (load(d / f"{name}_s{s}.json") for s in (0, 1, 2)) if r]
        return [r for r in runs if r.get("res") == res and r.get("eval", "test") == split]

    def ds(self, cat, name, key, split="test", res=DS_RES, need=NSEEDS):
        m, sd, n = ms([r["metrics"].get(key) for r in self.ds_runs(cat, name, split, res)])
        return (m, sd, n) if n >= need else (None, None, n)

    def fid(self, setname):
        self.used_sets.add(setname)
        return load(self.res / "fidelity" / f"{setname.replace('/', '__')}.json") or {}

    def yld(self, setname, dec="road_full_s0"):
        """Anomaly yield (%): share of the generated images whose Road-Decoder mask is not empty."""
        self.used_sets.add(setname)
        r = load(self.res / "labels" / f"{setname.replace('/', '__')}__{dec}.json")
        return None if not r or r.get("empty_rate") is None else 100 * (1 - r["empty_rate"])

    def gen(self, setname):
        self.used_sets.add(setname)
        return load(self.res / "gen" / f"{setname.replace('/', '__')}.json") or {}

    def cost(self):
        out = {}
        for f in sorted((self.res / "cost").glob("cost_*.json")):
            for r in load(f) or []:
                out[(r["backbone"], r["res"])] = r
        return out

    # ------------------------------------------------------------------ static facts
    def static(self):
        kb = load(self.prompts / "kb.json") or {}
        self.fact("kb.n", sum(len(v) for k, v in kb.items() if isinstance(v, list) and k != "sources"), 0)
        # prompt provenance: attempts of the format check, fall-backs to the request, camera prefixes
        for cond in ("brief", "llm", "llm_schema", "llm_know", "full"):
            prov = []
            for cat in CATS:
                d = load(self.prompts / f"{cat}_{cond}.json") or {}
                prov += d.get("provenance", [])
            if not prov:
                continue
            self.fact(f"prompts.{cond}.n", len(prov), 0)
            self.fact(f"prompts.{cond}.first_try", sum(1 for x in prov if x.get("tries", 0) <= 1 and x["prompt"] != x["request"]
                                                       or cond == "brief"), 0)
            self.fact(f"prompts.{cond}.fallback", sum(1 for x in prov if cond != "brief" and x["prompt"] == x["request"]), 0)
            self.fact(f"prompts.{cond}.words", sum(x["content_words"] for x in prov) / len(prov), 1)
        lock = Path(__file__).resolve().parents[1] / "setup" / "requirements.lock"
        ver = {}
        if lock.exists():
            for line in lock.read_text().splitlines():
                m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line.strip())
                if m:
                    ver[m.group(1).lower()] = m.group(2)
        t = ver.get("torch", "")
        self.facts["sw.torch"] = t.split("+")[0] or None
        cu = re.search(r"\+cu(\d+)(\d)$", t)
        self.facts["sw.cuda"] = f"{cu.group(1)}.{cu.group(2)}" if cu else None
        self.facts["sw.diffusers"] = ver.get("diffusers")
        self.facts["sw.smp"] = ver.get("segmentation-models-pytorch")
        for k in ("sw.torch", "sw.cuda", "sw.diffusers", "sw.smp"):
            self.fmt[k] = ("str", False)

    # ------------------------------------------------------------------ data and composition
    def table_data(self):
        cols, csvr = {}, []
        for cat in CATS:
            sp = load(self.res / "data" / f"splits_{cat}.json")
            if not sp:
                continue
            npool, ntest, nlab, nte = sp.get("n_pool_total"), sp.get("n_test_total"), len(sp["label"]), len(sp["test"])
            glab, gte = len({sequence_of(cat, x) for x in sp["label"]}), len({sequence_of(cat, x) for x in sp["test"]})
            lab = set(sp["label"])     # validation frames of the downstream pilots (rdm.downstream.val_ids)
            val = [x for x in sp.get("pool", []) if x not in lab]
            if cat == "thrown":
                vids = {x.rsplit("_", 1)[0] for x in lab}
                val = [x for x in val if x.rsplit("_", 1)[0] not in vids]
            gval = len({sequence_of(cat, x) for x in val})
            for k, v in (("pool", npool), ("testall", ntest), ("label", nlab), ("test", nte), ("label.groups", glab), ("test.groups", gte),
                         ("val", len(val)), ("val.groups", gval)):
                self.fact(f"data.{cat}.{k}", v, 0)
            unit = "videos" if cat == "thrown" else "seq."
            cols[cat] = [("Dataset", DATASET[cat]), ("Camera", CAMERA[cat]), ("Reference masks", MASK_SRC[cat]),
                         ("Split", SPLIT_RULE[cat]), ("Training pool (frames)", f"{npool:,}"), ("Test pool (frames)", f"{ntest:,}"),
                         ("Label set (frames)", f"{nlab} ({glab} {unit})"), ("Validation frames", f"{len(val)} ({gval} {unit})"),
                         ("Test frames used", f"{nte} ({gte} {unit})")]
            csvr.append([cat, npool, ntest, nlab, len(val), nte])
        if not cols:
            return
        cats = [c for c in CATS if c in cols]
        rows = [f"{k} & " + " & ".join(dict(cols[c])[k] for c in cats) + " \\\\" for k, _ in cols[cats[0]]]
        self._write("tab_data", table("tab:data", "Real highway-surveillance datasets and their reference masks: released polygons for "
                    "TUMTraf-Accid3nD, and masks from box-prompted SAM for RAOD, whose public release provides boxes only. Training and test "
                    "partitions are disjoint by the stated rule (numbers of videos or sequences in parentheses). The label set trains every "
                    "label branch and the domain adapters; the validation frames, frames of the training pool outside the label set (for RAOD, "
                    "only frames of training videos without a label frame), are used only to fix the downstream protocol; the test frames "
                    "are used only for scoring.",
                    "@{}l" + "l" * len(cats) + "@{}", " & " + " & ".join(CAT_NAME[c] for c in cats) + " \\\\", rows))
        self._csv("data", ["cat", "pool", "test_pool", "label", "val", "test_used"], csvr)

    def table_composition(self):
        groups = []
        for cat in CATS:
            for bb, r in ROUTED:
                groups.append(("RoadDM (adapter)", bb, r, "full", cat))
        for cat in CATS:
            for bb, r in CELLS:
                groups.append(("Backbone $\\times$ res. (frozen)", bb, r, "full_noad", cat))
        for cat in CATS:
            for cond in ("brief", "llm", "llm_schema", "llm_know"):
                groups.append(("Prompt study (frozen)", "sd21b", 512, f"{cond}_noad", cat))
        for k in (20, 40, 100):
            groups.append((f"Steps, $K$={k} (adapter)", "sd21b", 512, f"full_k{k}", "thrown"))
        agg = {}
        for purpose, bb, r, cond, cat in groups:
            g = self.gen(f"{bb}_{r}/{cat}/{cond}")
            if not g:
                continue
            key = (purpose, bb, r, cond.split("_k")[0] if cond.startswith("full_k") else cond)
            a = agg.setdefault(key, {"sets": 0, "images": 0, "cats": set()})
            a["sets"] += 1
            a["images"] += int(g.get("n", 0))
            a["cats"].add(cat)
        rows, csvr, tot = [], [], 0
        for (purpose, bb, r, cond), a in agg.items():
            tot += a["images"]
            pname = {"full": "RoadPrompt", "brief": "brief request", "llm": "LLM rewrite", "llm_schema": "LLM + schema",
                     "llm_know": "LLM + knowledge"}.get(cond.replace("_noad", ""), cond)
            rows.append(f"{purpose} & {BB_NAME[bb]} & ${r}^2$ & {pname} & {len(a['cats'])} & {a['sets']} & "
                        f"{a['images']:,} \\\\")
            csvr.append([purpose, bb, r, cond, len(a["cats"]), a["sets"], a["images"]])
        rows.append(f"\\midrule\nTotal & & & & & {sum(a['sets'] for a in agg.values())} & {tot:,} \\\\")
        self.fact("gen.total", tot, 0)
        self.fact("gen.sets", sum(a["sets"] for a in agg.values()), 0)
        self._write("tab_composition", table("tab:composition", "Generated image--mask sets used in this paper (300 images per set; "
                    "150 for the sampling-step sweep). Every image is generated from noise; its mask is predicted by the label branch of the set. "
                    "Adapter: sampled with the domain adapter of the backbone; frozen: without it; Cat.: number of categories.",
                    "@{}lllllrr@{}", "Purpose & Backbone & Res. & Prompts & Cat. & Sets & Images \\\\", rows))
        self._csv("composition", ["purpose", "backbone", "res", "cond", "n_cats", "sets", "images"], csvr)

    # ------------------------------------------------------------------ E1 + E4 masks
    def table_masks(self):
        rows, csvr = [], []
        best = {}
        alt = self.p4_alt()
        shown = ([(v, "") for v, *_ in VARIANTS] + ([("road_base", alt), ("road_full", alt)] if alt else [])
                 + [(b, "") for b, _ in BRANCHES[:3]])
        for cat in CATS:              # bold: best of every row shown, the rows with the other P4 source included
            for k in ("iou", "bf", "box_f1"):
                vals = {(d, t): self.dec("sd21b_512", cat, d, k, t)[0] for d, t in shown}
                vals = {a: b for a, b in vals.items() if b is not None}
                best[(cat, k)] = max(vals, key=vals.get) if vals else None
        def line(name, d, h, dec, tag=""):
            runs = next((r for r in (self.dec_runs("sd21b_512", c, dec, tag) for c in CATS) if r), [])
            par = runs[0]["params_M"] if runs else None
            key = dec + (f".{tag}" if tag else "")
            cells_ = []
            for cat in CATS:
                for k in ("iou", "bf", "ap", "box_f1"):
                    m, s, n = self.dec("sd21b_512", cat, dec, k, tag)
                    self.fact(f"mask.{cat}.{key}.{k}", m)
                    self.fact(f"mask.{cat}.{key}.{k}.sd", s)
                    if k != "ap":
                        cells_.append(cell(m, s, n, nd=1, bold=(best.get((cat, k)) == (dec, tag))))
            self.fact(f"mask.{key}.params", par)
            csvr.append([key] + [self.dec("sd21b_512", c, dec, k, tag)[0] for c in CATS for k in ("iou", "bf", "ap")] + [par])
            return f"{name} & {'--' if par is None else f'{par:.2f}'} & " + " & ".join(cells_) + " \\\\"
        for v, d, h in VARIANTS:
            rows.append(line({"road_base": "Road-Decoder, base", "road_dfpq": "\\quad + DFPQ", "road_hrca": "\\quad + HRCA",
                              "road_full": "\\quad + DFPQ + HRCA (full)"}[v], d, h, v))
        if alt:   # P4-source ablation: the same decoders with the other stride-4 map
            src = {"p4up": "$P_4$ up-sampled", "p4vae": "$P_4$ from VAE"}[alt]
            rows.append(line(f"Base, {src}", "", "", "road_base", alt))
            rows.append(line(f"Full, {src}", "", "", "road_full", alt))
            for cat in CATS:
                for k in ("iou", "bf", "ap"):
                    for v in ("road_base", "road_full"):
                        a, b = self.facts.get(f"mask.{cat}.{v}.{k}"), self.facts.get(f"mask.{cat}.{v}.{alt}.{k}")
                        if a is not None and b is not None:   # adopted minus alternative source
                            self.fact(f"p4.{cat}.{v}.{k}", a - b, 2, signed=True)
        rows.append("\\midrule")
        for b, name in BRANCHES[:3]:
            rows.append(line(name, "", "", b))
        for cat in CATS:   # E1 effects (percentage points)
            g = lambda v, k: self.facts.get(f"mask.{cat}.{v}.{k}")
            for k in ("iou", "bf", "ap"):
                for a, b, nm in (("road_dfpq", "road_base", "dfpq"), ("road_hrca", "road_base", "hrca"), ("road_full", "road_dfpq", "hrca_on_dfpq"),
                                 ("road_full", "road_hrca", "dfpq_on_hrca"), ("road_full", "road_base", "both")):
                    if g(a, k) is not None and g(b, k) is not None:
                        self.fact(f"e1.{cat}.{nm}.{k}", g(a, k) - g(b, k), 2, signed=True)
        hdr = ("\\multirow{2}{*}{Label branch} & Params & "
               + " & ".join(f"\\multicolumn{{3}}{{c}}{{{CAT_NAME[c]}}}" for c in CATS) + " \\\\\n"
               + "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
               + " & (M) & " + " & ".join("IoU & BF & F1$_{\\text{box}}$" for _ in CATS) + " \\\\")
        adopted = next((r.get("p4") for cat in CATS for r in self.dec_runs("sd21b_512", cat, "road_full")), None) or "up"
        self.facts["p4.adopted"] = adopted
        self.fmt["p4.adopted"] = ("str", False)
        p4_note = {"vae": " Road-Decoder rows take the stride-4 map $P_4$ from the frozen VAE decoder; rows marked ``$P_4$ up-sampled'' "
                          "use the up-sampled stride-8 level instead.",
                   "up": " Road-Decoder rows use the up-sampled stride-8 level as $P_4$; rows marked ``$P_4$ from VAE'' fuse the frozen "
                         "VAE-decoder map into it."}[adopted] if alt else ""
        self._write("tab_masks", table("tab:decoder", "Mask quality of the label branches against the human annotations of the held-out real "
                    "test images (\\%, mean$\\pm$s.d. over three seeds; the DiffuMask-style branch only thresholds the phrase attention "
                    "and is training-free). All branches read the same frozen SD~2.1-base U-Net features and attention maps at $512^2$; the trained "
                    "branches use the same 300 labeled images and 3,000 iterations. IoU and BF are computed against the "
                    "masks (box-prompted SAM masks for thrown objects, released polygons for pedestrians); F1$_{\\text{box}}$ matches the boxes of "
                    "the predicted connected components with the human boxes at IoU$\\ge$0.5. Params: trainable parameters of the branch "
                    "(millions)." + p4_note + " Bold: best per column.",
                    "@{}lr" + "rrr" * len(CATS) + "@{}", hdr, rows))
        self._csv("masks", ["branch"] + [f"{c}_{k}" for c in CATS for k in ("iou", "bf", "ap")] + ["params_M"], csvr)

    def per_sequence(self):
        """Mask IoU of the label branches on each test sequence (pooled TP/FP/FN, mean over seeds)."""
        for cat in CATS:
            d = self.res / "decoders" / "sd21b_512" / cat
            for dec in [v for v, *_ in VARIANTS] + [b for b, _ in BRANCHES[:3]]:
                per = {}
                for sd in (0, 1, 2):
                    pi = load(d / f"{dec}_s{sd}_per_image.json")
                    if not pi or any(r.get("tp") is None for r in pi):
                        continue
                    acc = {}
                    for r in pi:
                        q = acc.setdefault(sequence_of(cat, r["id"]), [0, 0, 0])
                        q[0] += r["tp"]; q[1] += r["fp"]; q[2] += r["fn"]
                    for seq, (tp, fp, fn) in acc.items():
                        per.setdefault(seq, []).append(100 * tp / max(1, tp + fp + fn))
                if cat == "pedestrian":
                    for seq, v in per.items():
                        self.fact(f"mask.{cat}.{dec}.iou.{seq}", float(np.mean(v)))

    def paired_tests(self, boot: int = 1000):
        """Paired cluster bootstrap for decoder comparisons A - B (percentage points, 95% CI). Test frames of one RAOD
        video, or of one 10-s block of one TUMTraf camera, are correlated, so each resample draws these groups with
        replacement and recomputes, for both branches, the statistic of the table: pooled IoU (from per-image TP/FP/FN)
        and mean BF, each averaged over the seeds of the branch. Runs that stored only per-image IoU fall back to the mean
        per-image IoU (marked in the CSV)."""
        pairs = [("road_dfpq", "road_base", "dfpq"), ("road_hrca", "road_base", "hrca"), ("road_full", "road_dfpq", "hrca_on_dfpq"),
                 ("road_full", "road_hrca", "dfpq_on_hrca"), ("road_full", "road_base", "both"), ("road_full", "datasetdm", "vs_datasetdm"),
                 ("road_full", "firedm", "vs_firedm"), ("road_full", "diffumask", "vs_diffumask")]
        alt = self.p4_alt()
        if alt:
            pairs += [("road_base", f"road_base|{alt}", "p4_base"), ("road_full", f"road_full|{alt}", "p4_full")]
        rng = np.random.default_rng(0)
        rows = []
        for cat in CATS:
            d = self.res / "decoders" / "sd21b_512" / cat

            def per_image(spec):
                """{id: [(tp, fp, fn, iou, bf) per seed]}"""
                dec, _, tag = spec.partition("|")
                runs = []
                for sd in (0, 1, 2):
                    pi = load(d / f"{dec}_s{sd}{('_' + tag) if tag else ''}_per_image.json")
                    if pi:
                        runs.append({r["id"]: (r.get("tp"), r.get("fp"), r.get("fn"), r["iou"], r["bf"]) for r in pi})
                return runs

            def stat(runs, ids, idx, pooled):
                vals_iou, vals_bf = [], []
                for run in runs:
                    arr = np.array([run[i] for i in ids], dtype=float)[idx]          # (..., n, 5)
                    if pooled:
                        tp, fp, fn = arr[..., 0].sum(-1), arr[..., 1].sum(-1), arr[..., 2].sum(-1)
                        vals_iou.append(tp / np.maximum(1, tp + fp + fn))
                    else:
                        vals_iou.append(arr[..., 3].mean(-1))
                    vals_bf.append(arr[..., 4].mean(-1))
                return 100 * np.mean(vals_iou, 0), 100 * np.mean(vals_bf, 0)

            cache = {}
            for a, b, nm in pairs:
                A = cache.setdefault(a, per_image(a))
                B = cache.setdefault(b, per_image(b))
                if not A or not B:
                    continue
                ids = sorted(set.intersection(*[set(r) for r in A + B]))
                if len(ids) < 10:
                    continue
                pooled = all(r[i][0] is not None for r in A + B for i in ids)
                n = len(ids)
                full = np.arange(n)
                ia, ba = stat(A, ids, full, pooled)
                ib, bb_ = stat(B, ids, full, pooled)
                groups = {}
                for k_, sid in enumerate(ids):
                    groups.setdefault(group_of(cat, sid), []).append(k_)
                glist = [np.array(v) for v in groups.values()]
                ra, rba, rb, rbb = [], [], [], []
                for _ in range(boot):
                    idx = np.concatenate([glist[g] for g in rng.integers(0, len(glist), len(glist))])
                    x1, x2 = stat(A, ids, idx, pooled)
                    y1, y2 = stat(B, ids, idx, pooled)
                    ra.append(x1); rba.append(x2); rb.append(y1); rbb.append(y2)
                ra, rba, rb, rbb = map(np.array, (ra, rba, rb, rbb))
                self.fact(f"ci.{cat}.groups", len(glist), 0)
                for k, mean, bs in (("iou", ia - ib, ra - rb), ("bf", ba - bb_, rba - rbb)):
                    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
                    self.fact(f"ci.{cat}.{nm}.{k}", float(mean), 2, signed=True)
                    self.fact(f"ci.{cat}.{nm}.{k}.lo", float(lo), 2, signed=True)
                    self.fact(f"ci.{cat}.{nm}.{k}.hi", float(hi), 2, signed=True)
                    self.facts[f"ci.{cat}.{nm}.{k}.sig"] = "yes" if (lo > 0 or hi < 0) else "no"
                    self.fmt[f"ci.{cat}.{nm}.{k}.sig"] = ("str", False)
                    rows.append([cat, nm, k, n, len(glist), len(A), len(B), "pooled" if (pooled and k == "iou") else "mean_per_image",
                                 float(mean), float(lo), float(hi)])
        self._csv("paired_tests", ["cat", "comparison", "metric", "n_images", "n_groups", "seeds_a", "seeds_b", "statistic",
                                   "diff_pp", "ci_lo", "ci_hi"], rows)

    def table_label_downstream(self):
        rows, csvr = [], []
        for dec, name in BRANCHES:
            nm = "S512" if dec == "road_full" else f"S512_{dec}"
            cells_ = []
            for cat in CATS:
                m, s, n = self.ds(cat, nm, "iou")
                self.fact(f"lds.{cat}.{dec}.iou", m)
                self.fact(f"lds.{cat}.{dec}.iou.sd", s)
                cells_.append(cell(m, s, n))
                fg = (load(self.res / "labels" / f"sd21b_512__{cat}__full__{dec}_s0.json") or {}).get("fg_mean")
                self.fact(f"lds.{cat}.{dec}.fg", None if fg is None else 100 * fg)
            rows.append(f"{name} & " + " & ".join(cells_) + " \\\\")
            csvr.append([dec] + [self.ds(c, nm, "iou")[0] for c in CATS])
        self._write("tab_label_ds", table("tab:labelds", "Downstream IoU (\\%) on the real test images when the U-Net is trained only on the "
                    "same 300 generated $512^2$ images (the routed SD~2.1-base set, sampled with the domain adapter) whose masks are predicted by "
                    "the seed-0 model of each label branch (U-Net at $768^2$; mean$\\pm$s.d. over three seeds).",
                    "@{}l" + "r" * len(CATS) + "@{}", "Label branch & " + " & ".join(CAT_NAME[c] for c in CATS) + " \\\\", rows))
        self._csv("label_ds", ["branch"] + [f"{c}_iou" for c in CATS], csvr)

    # ------------------------------------------------------------------ E0
    def ds_res_pilot(self):
        """Protocol pilots on validation frames (training-pool frames outside the label set; never the test split):
        downstream resolution (real-only U-Net, 300 label images, batch 8, three seeds) and the handling of generated pairs
        with an empty mask (all pairs, non-empty pairs, a random subset of the same size)."""
        for res in (512, 768, 1024):
            per = []
            for cat in CATS:
                m, sd, n = self.ds(cat, f"R300_r{res}val", "iou", split="val", res=res)
                self.fact(f"dsres.{cat}.{res}.iou", m)
                per.append(m)
            self.fact(f"dsres.{res}.iou", catmean(per)[0])
        for cat in CATS:
            runs = self.ds_runs(cat, "R300_r768val", split="val", res=768)
            self.fact(f"dsval.{cat}.n", runs[0].get("n_eval") if runs else None, 0)
        for cat, c in (("thrown", "sd21b_512"), ("pedestrian", "sd21v_768")):
            for v in ("all", "nonempty", "random"):
                m, sd, n = self.ds(cat, f"S_{c}_{v}_val", "iou", split="val")
                self.fact(f"dsfilt.{cat}.{v}.iou", m)
                runs = self.ds_runs(cat, f"S_{c}_{v}_val", split="val")
                self.fact(f"dsfilt.{cat}.{v}.n", runs[0].get("n_train") if runs else None, 0)
            g = lambda v: self.facts.get(f"dsfilt.{cat}.{v}.iou")
            self.fact(f"dsfilt.{cat}.delta", None if g("nonempty") is None or g("all") is None else g("nonempty") - g("all"), 2, signed=True)
            self.fact(f"dsfilt.{cat}.delta_random", None if g("nonempty") is None or g("random") is None else g("nonempty") - g("random"),
                      2, signed=True)

    def supp_tables(self):
        """Tables of the Supplementary Material: protocol pilots on validation frames and example prompts."""
        f = lambda m, sd: "--" if m is None else (f"{m:.1f}" + ("" if sd is None else f" $\\pm$ {sd:.1f}"))
        ra = []
        for res in (512, 768, 1024):
            cells_ = [f(*self.ds(c, f"R300_r{res}val", "iou", split="val", res=res)[:2]) for c in CATS]
            mean = self.facts.get(f"dsres.{res}.iou")
            ra.append(f"${res}^2$ & " + " & ".join(cells_) + f" & {'--' if mean is None else f'{mean:.1f}'} \\\\")
        rb = []
        for v, name in (("all", "all 300 pairs"), ("nonempty", "pairs with a non-empty mask"), ("random", "random subset, same size")):
            cells_ = []
            for cat, c in (("thrown", "sd21b_512"), ("pedestrian", "sd21v_768")):
                m, sd, n = self.ds(cat, f"S_{c}_{v}_val", "iou", split="val")
                nn_ = self.facts.get(f"dsfilt.{cat}.{v}.n")
                cells_ += ["--" if nn_ is None else f"{nn_:.0f}", f(m, sd)]
            rb.append(f"{name} & " + " & ".join(cells_) + " \\\\")
        nv = lambda c: self.facts.get(f"dsval.{c}.n")
        tex = ("\\begin{table}[!htbp]\n\\centering\n\\caption{Protocol pilots on the validation frames (frames of the training pool outside "
               "the label set: " + " and ".join(f"{'--' if nv(c) is None else f'{nv(c):.0f}'} {CAT_NAME[c].lower()} frames" for c in CATS)
               + "; never the test split). IoU in \\%, mean $\\pm$ s.d. over three seeds. (a) U-Net trained on the 300 real label images "
               "at three resolutions. (b) U-Net at $768^2$ trained on generated pairs of the routed $512^2$ thrown-object and $768^2$ "
               "pedestrian sets (Road-Decoder masks): all pairs, only the pairs with a non-empty mask, or a random subset of the same size.}\n"
               "\\label{tab:S-pilots}\n\\small\n"
               "\\begin{tabular}[t]{@{}lrrr@{}}\n\\toprule\n\\multicolumn{4}{@{}l}{(a) Downstream resolution} \\\\\n"
               "Resolution & Thrown & Pedestrian & Mean \\\\\n\\midrule\n" + "\n".join(ra) + "\n\\bottomrule\n\\end{tabular}\\hfill\n"
               "\\begin{tabular}[t]{@{}lrrrr@{}}\n\\toprule\n\\multicolumn{5}{@{}l}{(b) Generated pairs with an empty mask} \\\\\n"
               "Training pairs & $n$ & Thrown & $n$ & Pedestrian \\\\\n\\midrule\n" + "\n".join(rb) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
        self._write("tabS_pilots", tex)
        esc = lambda t: (t.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("$", "\\$")
                         .replace("#", "\\#").replace("_", "\\_").replace("{", "\\{").replace("}", "\\}").replace("~", "\\~{}"))
        rows = []
        for cat in CATS:
            rows.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{{CAT_NAME[cat]}}}}} \\\\")
            for cond, name, *_ in CONDS:
                d = load(self.prompts / f"{cat}_{cond}.json") or {}
                pr = (d.get("prompts") or ["--"])[0]
                rows.append(f"{name} & {esc(pr)} \\\\")
            rows.append("\\midrule")
        if rows:
            rows.pop()
        self._write("tabS_prompts", "\\begin{table}[!htbp]\n\\centering\n\\caption{The first prompt of every prompt condition "
                    "(request 1, seed 1) for both categories; all prompts are released with their seeds and raw model outputs.}\n"
                    "\\label{tab:S-prompts}\n\\small\n\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.2\\textwidth}"
                    ">{\\raggedright\\arraybackslash}p{0.76\\textwidth}@{}}\n\\toprule\nCondition & Prompt \\\\\n\\midrule\n"
                    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    def summary_ranges(self):
        """Unsigned ranges for the abstract and the conclusions: gain of the full Road-Decoder over the DatasetDM- and
        DiffuMask-style label branches (IoU points, both categories)."""
        g = [self.facts.get(f"ci.{c}.vs_{b}.iou") for c in CATS for b in ("datasetdm", "diffumask")]
        g = [v for v in g if v is not None]
        if g:
            self.fact("e4.gain.min", min(g), 0)
            self.fact("e4.gain.max", max(g), 0)

    def table_e0(self):
        rows, csvr = [], []
        base = {(cat, k): self.ds(cat, "R300", k)[0] for cat in CATS for k in ("iou", "ap", "bf", "box_f1")}
        for nm, desc, res in E0:
            cells_ = []
            for cat in CATS:
                for k in ("iou", "ap", "box_f1"):
                    m, s, n = self.ds(cat, nm, k)
                    self.fact(f"e0.{cat}.{nm}.{k}", m)
                    self.fact(f"e0.{cat}.{nm}.{k}.sd", s)
                    if nm != "R300" and m is not None and base[(cat, k)] is not None:
                        self.fact(f"e0.{cat}.{nm}.{k}.delta", m - base[(cat, k)], 2, signed=True)
                    cells_.append(cell(m, s, n) if k != "ap" else cell(m, None, 1))
                bf = self.ds(cat, nm, "bf")[0]
                self.fact(f"e0.{cat}.{nm}.bf", bf)
            rows.append(f"{desc} & {res} & " + " & ".join(cells_) + " \\\\")
            csvr.append([nm] + [self.ds(c, nm, k)[0] for c in CATS for k in ("iou", "ap", "bf", "box_f1")])
            if nm in ("R300", "S900"):
                rows.append("\\midrule")
        hdr = ("\\multirow{2}{*}{Training images} & \\multirow{2}{*}{Generated at} & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{CAT_NAME[c]}}}" for c in CATS)
               + " \\\\\n & & " + " & ".join("IoU & AP & F1$_{\\text{box}}$" for _ in CATS) + " \\\\")
        self._write("tab_e0", table("tab:downstream", "Downstream segmentation on the real test images (\\%) with real, synthetic, or mixed "
                    "training images (U-Net at $768^2$); synthetic sets are the routed RoadDM sets with Road-Decoder masks. IoU: mean$\\pm$s.d. over three "
                    "seeds; AP: mean; F1$_{\\text{box}}$: component boxes matched with the human boxes at IoU$\\ge$0.5, mean$\\pm$s.d.",
                    "@{}ll" + "rrr" * len(CATS) + "@{}", hdr, rows, sep="2.5pt"))
        self._csv("e0", ["setting"] + [f"{c}_{k}" for c in CATS for k in ("iou", "ap", "bf", "box_f1")], csvr)

    # ------------------------------------------------------------------ domain adapter
    def table_adapter(self):
        rows, csvr = [], []
        for cat in CATS:
            ref0 = self.fid(f"sd21b_512/{cat}/full") or {}
            nnr = load(self.res / "nnref" / f"{cat}.json") or {}
            rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{CAT_NAME[cat]}}}}} \\\\")
            for bb, r in ROUTED:
                c = f"{bb}_{r}"
                for tag, name in (("full_noad", "frozen"), ("full", "adapter")):
                    f = self.fid(f"{c}/{cat}/{tag}")
                    if not f:
                        continue
                    k = f"ad.{cat}.{c}.{name}"
                    for key, val, nd in (("kid", f.get("kid_x1000"), 1), ("c2st", f.get("c2st_acc"), 2),
                                         ("c2st_ref", f.get("c2st_ref_acc"), 2), ("c2st_lab", f.get("c2st_lab_acc"), 2),
                                         ("c2st_lab_ref", f.get("c2st_lab_ref_acc"), 2), ("nn", f.get("nn_sim_mean"), 3),
                                         ("nn_ref", f.get("nn_sim_ref_mean"), 3), ("dup", 100 * f["nn_dup95"] if "nn_dup95" in f else None, 1),
                                         ("dup_ref", 100 * f["nn_dup95_ref"] if "nn_dup95_ref" in f else None, 1),
                                         ("clip", f.get("clip_t"), 2)):
                        self.fact(f"{k}.{key}", val, nd)
                    pair = lambda a, b: "--" if a is None else (f"{a:.2f}" + ("" if b is None else f" ({b:.2f})"))
                    ca = 100 * f["camera_agree"] if "camera_agree" in f else None
                    self.fact(f"{k}.ca", ca, 1)
                    yl = self.yld(f"{c}/{cat}/{tag}")
                    self.fact(f"{k}.yield", yl, 1)
                    rows.append(f"${r}^2$ {BB_NAME[bb]} & {name} & {cell(f.get('kid_x1000'), nd=1)} & {cell(ca, nd=1)} & {cell(yl, nd=1)} & "
                                f"{pair(f.get('c2st_acc'), f.get('c2st_ref_acc'))} & {pair(f.get('c2st_lab_acc'), f.get('c2st_lab_ref_acc'))} & "
                                f"{cell(f.get('nn_sim_mean'), nd=3)} & {cell(100 * f['nn_dup95'] if 'nn_dup95' in f else None, nd=1)} \\\\")
                    csvr.append([cat, bb, r, name, f.get("kid_x1000"), f.get("c2st_acc"), f.get("c2st_ref_acc"), f.get("c2st_lab_acc"),
                                 f.get("c2st_lab_ref_acc"), f.get("nn_sim_mean"), f.get("nn_dup95"), f.get("nn_sim_ref_mean"),
                                 f.get("nn_dup95_ref")])
            if ref0.get("nn_sim_ref_mean") is not None:   # real frames against the same label frames
                ca_r = 100 * ref0["camera_agree_ref"] if "camera_agree_ref" in ref0 else None
                rows.append(f"Real, test split & -- & -- & {cell(ca_r, nd=1)} & -- & -- & -- & {ref0['nn_sim_ref_mean']:.3f} & "
                            f"{100 * ref0.get('nn_dup95_ref', 0):.1f} \\\\")
            if nnr.get("nn_pool_mean") is not None:
                rows.append(f"Real, training pool & -- & -- & -- & -- & -- & -- & {nnr['nn_pool_mean']:.3f} & {100 * nnr['nn_pool_dup95']:.1f} \\\\")
            for nm, name in (("S900_noad", "frozen"), ("S900", "adapter"), ("R300+S900_noad", "frozen"), ("R300+S900", "adapter")):
                m, sd, n = self.ds(cat, nm, "iou")
                self.fact(f"ad.{cat}.{nm}.iou", m)
                self.fact(f"ad.{cat}.{nm}.iou.sd", sd)
            a, b = self.ds(cat, "S900", "iou")[0], self.ds(cat, "S900_noad", "iou")[0]
            if a is not None and b is not None:
                self.fact(f"ad.{cat}.S900.delta", a - b, 2, signed=True)
            a, b = self.ds(cat, "R300+S900", "iou")[0], self.ds(cat, "R300+S900_noad", "iou")[0]
            if a is not None and b is not None:
                self.fact(f"ad.{cat}.R300+S900.delta", a - b, 2, signed=True)
            ref = self.fid(f"sd21b_512/{cat}/full")
            if ref:
                self.fact(f"ad.{cat}.ca_ref", 100 * ref["camera_agree_ref"] if "camera_agree_ref" in ref else None, 1)
                self.fact(f"ad.{cat}.c2st_ref", ref.get("c2st_ref_acc"), 2)
                self.fact(f"ad.{cat}.c2st_lab_ref", ref.get("c2st_lab_ref_acc"), 2)
                self.fact(f"ad.{cat}.nn_ref", ref.get("nn_sim_ref_mean"), 3)
                self.fact(f"ad.{cat}.dup_ref", 100 * ref["nn_dup95_ref"] if "nn_dup95_ref" in ref else None, 1)
            for c2, st in (nnr.get("sets") or {}).items():
                self.fact(f"ad.{cat}.{c2.replace('/', '.')}.dup_frames", st.get("dup_distinct_label_frames"), 0)
            self.fact(f"ad.{cat}.nn_pool", nnr.get("nn_pool_mean"), 3)
            self.fact(f"ad.{cat}.dup_pool", 100 * nnr["nn_pool_dup95"] if "nn_pool_dup95" in nnr else None, 1)
            rows.append("\\midrule")
        if rows and rows[-1] == "\\midrule":
            rows.pop()
        # summary ranges over the routed branches (adapter versus frozen, same prompts and seeds)
        drops, cas, c2 = {c: [] for c in CATS}, [], []
        for cat in CATS:
            for bb, r in ROUTED:
                k0, k1 = self.facts.get(f"ad.{cat}.{bb}_{r}.frozen.kid"), self.facts.get(f"ad.{cat}.{bb}_{r}.adapter.kid")
                if k0 and k1 is not None:
                    drops[cat].append(100 * (1 - k1 / k0))
                if self.facts.get(f"ad.{cat}.{bb}_{r}.adapter.ca") is not None:
                    cas.append(self.facts[f"ad.{cat}.{bb}_{r}.adapter.ca"])
                if self.facts.get(f"ad.{cat}.{bb}_{r}.adapter.c2st") is not None:
                    c2.append(self.facts[f"ad.{cat}.{bb}_{r}.adapter.c2st"])
            if drops[cat]:
                self.fact(f"ad.{cat}.kid_drop.min", min(drops[cat]), 0)
                self.fact(f"ad.{cat}.kid_drop.max", max(drops[cat]), 0)
        alld = [v for c in CATS for v in drops[c]]
        if alld:
            self.fact("ad.kid_drop.min", min(alld), 0)
            self.fact("ad.kid_drop.max", max(alld), 0)
        if cas:
            self.fact("ad.ca.min", min(cas), 1)
        if c2:
            self.fact("ad.c2st.min", min(c2), 2)
            self.fact("ad.c2st.max", max(c2), 2)
        for bb in ("sd21b", "sd21v", "sdxl"):
            m = load(self.res / "adapters" / f"{bb}.json") or {}
            self.fact(f"ad.{bb}.train_min", m["train_sec"] / 60 if "train_sec" in m else None, 1)
            self.fact(f"ad.{bb}.params", m["n_params"] / 1e6 if "n_params" in m else None, 2)
            self.fact(f"ad.{bb}.n_images", m.get("n_images"), 0)
        self._write("tab_adapter", table("tab:adapter", "Domain adapter. Routed sets generated from the same prompts and seeds with the "
                    "frozen backbones and with their domain adapters. KID$\\times$1000 against the held-out real frames (lower is better); CA, "
                    "yield, C2ST, and NN as defined in Section~\\ref{sec:protocol} (CA of the real test frames: "
                    + " and ".join(f"{CAT_NAME[c].lower()} " + ("--" if self.facts.get(f"ad.{c}.ca_ref") is None else
                                                                   f"{self.facts[f'ad.{c}.ca_ref']:.1f}") for c in CATS) + "). "
                    "C2ST against the test or the label frames, in parentheses the same test between real frames (label versus test frames, "
                    "and unused training-pool frames versus label frames); the rows ``Real'' give the NN statistics for the held-out test frames and for training-pool frames outside the label set ("
                    + ", ".join(f"{'all ' if (load(self.res / 'nnref' / f'{c}.json') or {}).get('n_pool') == self.facts.get(f'data.{c}.pool', 0) - 300 else 'the first '}"
                                f"{(load(self.res / 'nnref' / f'{c}.json') or {}).get('n_pool', '--')} for {CAT_NAME[c].lower()}s" for c in CATS)
                    + "), which come from the same fixed cameras.", "@{}llrrrrrrr@{}",
                    "Branch & Generator & KID & CA & Yield & C2ST test & C2ST label & NN & $>0.95$ (\\%) \\\\", rows))
        self._csv("adapter", ["cat", "bb", "res", "generator", "kid_x1000", "c2st", "c2st_ref", "nn_mean", "dup95", "nn_ref_mean",
                              "dup95_ref"], csvr)

    # ------------------------------------------------------------------ E2 + E5
    def table_e2(self):
        cost = self.cost()
        rows, csvr = [], []
        for bb, r in CELLS:
            c = f"{bb}_{r}"
            routed = (bb, r) in ROUTED
            st = lambda cat: f"{c}/{cat}/full_noad"          # E2 compares the cells on their frozen backbones
            kid = catmean([self.fid(st(cat)).get("kid_x1000") for cat in CATS])
            clip = catmean([self.fid(st(cat)).get("clip_t") for cat in CATS])
            ca = catmean([100 * self.fid(st(cat))["camera_agree"] if "camera_agree" in self.fid(st(cat)) else None for cat in CATS])
            mask = catmean([self.dec(c, cat, "road_full", "iou")[0] for cat in CATS])
            yl = catmean([self.yld(st(cat)) for cat in CATS])
            dsn = f"S_{bb}_{r}_noad"
            dsv = catmean([self.ds(cat, dsn, "iou")[0] for cat in CATS])
            co = cost.get((bb, r), {})
            for key, val in (("kid", kid[0]), ("clip", clip[0]), ("ca", ca[0]), ("yield", yl[0]), ("mask", mask[0]), ("ds", dsv[0]),
                             ("s", co.get("sampling_s")), ("gb", co.get("peak_gb"))):
                self.fact(f"e2.{c}.{key}", val, 1 if key == "kid" else 2)
            for cat in CATS:
                self.fact(f"e2.{c}.{cat}.kid", self.fid(st(cat)).get("kid_x1000"), 1)
                self.fact(f"e2.{c}.{cat}.mask", self.dec(c, cat, "road_full", "iou")[0])
                self.fact(f"e2.{c}.{cat}.yield", self.yld(st(cat)), 1)
                self.fact(f"e2.{c}.{cat}.ds", self.ds(cat, dsn, "iou")[0])
            rows.append(f"${r}^2$ & {BB_NAME[bb]}{' (routed)' if routed else ''} & {cell(kid[0], nd=1)} & {cell(clip[0])} & {cell(ca[0], nd=1)} & "
                        f"{cell(yl[0], nd=1)} & {cell(mask[0])} & {cell(dsv[0])} & {cell(co.get('sampling_s'))} & {cell(co.get('peak_gb'))} \\\\")
            csvr.append([bb, r, routed, kid[0], clip[0], ca[0], yl[0], mask[0], dsv[0], co.get("sampling_s"), co.get("peak_gb")])
            if (bb, r) in (("sdxl", 512), ("sdxl", 768)):
                rows.append("\\midrule")
        self._write("tab_e2", table("tab:backbone", "Backbone, resolution, and routing on the frozen backbones (no domain adapter, so that "
                    "no cell samples with an adapter fitted at another resolution). Every cell generates the same prompts and seeds and trains "
                    "its own Road-Decoder (three seeds). Fidelity (KID$\\times$1000, lower is better; CLIP-T; camera agreement CA, \\%), yield (\\%; both Section~\\ref{sec:protocol}), "
                    "mask IoU on the real test images, and "
                    "downstream IoU with 300 synthetic images (U-Net at $768^2$) are averaged over the two categories; time and peak memory per image on one "
                    "RTX~4090.", "@{}llrrrrrrrr@{}", "\\multirow{2}{*}{Res.} & \\multirow{2}{*}{Backbone} & \\multirow{2}{*}{KID} & \\multirow{2}{*}{CLIP-T} & "
                    "\\multirow{2}{*}{CA} & \\multirow{2}{*}{Yield} & Mask & Downstr. & Time & Mem. \\\\\n & & & & & & IoU & IoU & (s) & (GB) \\\\", rows))
        self._csv("e2", ["backbone", "res", "routed", "kid_x1000", "clip_t", "camera_agree", "yield", "mask_iou", "downstream_iou", "sampling_s",
                         "peak_gb"], csvr)

    def table_cost(self):
        cost = self.cost()
        rows, csvr = [], []
        for bb, r in CELLS:
            co = cost.get((bb, r))
            if not co:
                continue
            c = f"{bb}_{r}"
            dec_ms = co.get("decoder_ms")
            tot = co["tap_ms"] + (dec_ms or 0)
            for k, v, nd in (("s", co["sampling_s"], 2), ("gb", co["peak_gb"], 2), ("tap", co["tap_ms"], 1), ("dec", dec_ms, 1),
                             ("pph", co.get("pairs_per_gpu_hour"), 0), ("bbparams", co.get("backbone_params_M"), 1),
                             ("decparams", co.get("decoder_params_M"), 2)):
                self.fact(f"cost.{c}.{k}", v, nd)
            if dec_ms is not None:
                self.fact(f"cost.{c}.share", 100 * (tot / 1000) / (co["sampling_s"] + tot / 1000), 1)
            rows.append(f"${r}^2$ & {BB_NAME[bb]}{' (routed)' if (bb, r) in ROUTED else ''} & {co.get('backbone_params_M', 0):,.1f} & "
                        f"{co['sampling_s']:.2f} & {co['tap_ms']:.0f} & {'--' if dec_ms is None else f'{dec_ms:.0f}'} & {co['peak_gb']:.2f} & "
                        f"{'--' if co.get('pairs_per_gpu_hour') is None else f'{co['pairs_per_gpu_hour']:,.0f}'} \\\\")
            csvr.append([bb, r, co.get("backbone_params_M"), co["sampling_s"], co["tap_ms"], dec_ms, co["peak_gb"], co.get("pairs_per_gpu_hour")])
        if ("sdxl", 768) in cost and ("sd21v", 768) in cost:
            a, b = cost[("sd21v", 768)], cost[("sdxl", 768)]
            self.fact("cost.route768.time_saving", 100 * (1 - a["sampling_s"] / b["sampling_s"]), 1)
            self.fact("cost.route768.mem_saving", 100 * (1 - a["peak_gb"] / b["peak_gb"]), 1)
        gpu = next(iter(cost.values()), {}).get("gpu", "")
        self.facts["cost.gpu"] = gpu
        self.fmt["cost.gpu"] = ("str", False)
        self._write("tab_cost", table("tab:compute", "Cost per generated image--mask pair on one NVIDIA RTX~4090 (48\\,GB; FP16, batch 1, "
                    "60 steps; mean of 10 timed runs after 3 warm-up runs). The tap is the extra U-Net pass of Section~\\ref{sec:train}; pairs per "
                    "GPU-hour $=3600/(\\text{sampling}+\\text{tap}+\\text{decoder})$.", "@{}llrrrrrr@{}",
                    "\\multirow{2}{*}{Res.} & \\multirow{2}{*}{Backbone} & Params & Sampling & Tap & Decoder & Peak mem. & Pairs per \\\\\n"
                    " & & (M) & (s) & (ms) & (ms) & (GB) & GPU-h \\\\", rows))
        self._csv("cost", ["backbone", "res", "params_M", "sampling_s", "tap_ms", "decoder_ms", "peak_gb", "pairs_per_gpu_hour"], csvr)

    # ------------------------------------------------------------------ E3
    def table_e3(self):
        rows, csvr = [], []
        for cond, name, l, sc, kn in CONDS:
            cw = ms([(load(self.prompts / f"{cat}_{cond}.json") or {}).get("mean_content_words") for cat in CATS])
            na = sum(sum(any(ord(ch) > 127 for ch in p) for p in (load(self.prompts / f"{cat}_{cond}.json") or {}).get("prompts", []))
                     for cat in CATS)
            self.fact(f"e3.{cond}.words", cw[0], 1)
            self.fact(f"e3.{cond}.nonascii", na, 0)
            from .prompts import keeps_camera
            allp = [p for cat in CATS for p in (load(self.prompts / f"{cat}_{cond}.json") or {}).get("prompts", [])]
            self.fact(f"e3.{cond}.n", len(allp), 0)
            self.fact(f"e3.{cond}.camera", sum(keeps_camera(p) for p in allp), 0)
            nm = "S_sd21b_512_noad" if cond == "full" else f"S512_{cond}_noad"
            sname = lambda cat: f"sd21b_512/{cat}/{cond}_noad"
            cells_ = []
            for cat in CATS:
                fd = self.fid(sname(cat))
                k = fd.get("kid_x1000")
                ca = 100 * fd["camera_agree"] if "camera_agree" in fd else None
                m, s, n = self.ds(cat, nm, "iou")
                yl = self.yld(sname(cat))
                self.fact(f"e3.{cat}.{cond}.kid", k, 1)
                self.fact(f"e3.{cat}.{cond}.ca", ca, 1)
                self.fact(f"e3.{cat}.{cond}.yield", yl, 1)
                self.fact(f"e3.{cat}.{cond}.clip", fd.get("clip_t"))
                self.fact(f"e3.{cat}.{cond}.iou", m)
                self.fact(f"e3.{cat}.{cond}.iou.sd", s)
                cells_ += [cell(k, nd=1), cell(ca, nd=1), cell(yl, nd=1), cell(m, s, n, nd=1)]
            mean_iou = ms([self.facts.get(f"e3.{c}.{cond}.iou") for c in CATS])[0]
            self.fact(f"e3.{cond}.iou", mean_iou)
            self.fact(f"e3.{cond}.ca", ms([self.facts.get(f"e3.{c}.{cond}.ca") for c in CATS])[0], 1)
            self.fact(f"e3.{cond}.yield", ms([self.facts.get(f"e3.{c}.{cond}.yield") for c in CATS])[0], 1)
            rows.append(f"{name} & {cell(cw[0], nd=1)} & " + " & ".join(cells_) + " \\\\")
            csvr.append([cond, cw[0], na] + [self.facts.get(f"e3.{c}.{cond}.{k}") for c in CATS for k in ("kid", "iou")])
        for a, b, nm in (("llm", "brief", "llm"), ("llm_schema", "llm", "schema"), ("llm_know", "llm", "know"), ("full", "llm_schema", "know_on_schema"),
                         ("full", "llm_know", "schema_on_know"), ("full", "brief", "all")):
            for c in CATS + [None]:
                ka = f"e3.{c}.{a}.iou" if c else f"e3.{a}.iou"
                kb = f"e3.{c}.{b}.iou" if c else f"e3.{b}.iou"
                if self.facts.get(ka) is not None and self.facts.get(kb) is not None:
                    self.fact((f"e3.{c}.d.{nm}" if c else f"e3.d.{nm}"), self.facts[ka] - self.facts[kb], 2, signed=True)
        hdr = ("\\multirow{2}{*}{Prompt condition} & \\multirow{2}{*}{Words} & "
               + " & ".join(f"\\multicolumn{{4}}{{c}}{{{CAT_NAME[c]}}}" for c in CATS)
               + " \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n & & " + " & ".join("KID & CA & Yield & IoU" for _ in CATS) + " \\\\")
        self._write("tab_e3", table("tab:promptsource", "Component ablation of RoadPrompt at $512^2$ (frozen SD~2.1-base without the domain "
                    "adapter, whose training captions resemble the brief request; 300 images per set, Road-Decoder masks). KID$\\times$1000 against the real test images (lower is better), camera agreement CA and yield (\\%, "
                    "Section~\\ref{sec:protocol}), and downstream IoU (\\%, U-Net at $768^2$) with the 300 synthetic images only (mean$\\pm$s.d., three seeds). Words: mean content words "
                    "per prompt; LLM: the large language model of RoadPrompt (Qwen2.5-7B-Instruct); the schema includes the format check.", "@{}lr" + "rrrr" * len(CATS) + "@{}", hdr, rows))
        self._csv("e3", ["cond", "words", "non_ascii"] + [f"{c}_{k}" for c in CATS for k in ("kid", "iou")], csvr)

    # ------------------------------------------------------------------ E6, t_tap, steps
    def table_e6(self):
        rows = []
        for cat in CATS:
            a = load(self.res / "agreement" / f"{cat}.json")
            if not a:
                continue
            g, r = a["agreement"], a["reference_test_metrics"]
            for k in ("iou", "dice", "bf"):
                self.fact(f"e6.{cat}.{k}", g.get(k))
            self.fact(f"e6.{cat}.ref", r.get("iou"))
            self.fact(f"e6.{cat}.n", g.get("n_images"), 0)
            rows.append(f"{CAT_NAME[cat]} & {cell(r.get('iou'))} & {cell(g.get('iou'))} & {cell(g.get('bf'))} & {g.get('n_images', '--')} \\\\")
        self._write("tab_e6", table("tab:agreement", "Agreement of the Road-Decoder masks of 300 generated $512^2$ images with an independent "
                    "segmenter trained only on 300 real images (U-Net, seed 0). The reference column gives that segmenter's IoU on the real test "
                    "images, i.e., the accuracy of the reference itself (\\%).", "@{}lrrrr@{}",
                    "Category & Reference IoU (real test) & Agreement IoU & Agreement BF & Images \\\\", rows))

    def table_ttap(self):
        rows = []
        for t, tag in ((1, ""), (100, "t100"), (300, "t300")):
            cells_ = []
            for k in ("iou", "bf", "ap"):
                m, s, n = self.dec("sd21b_512", "thrown", "road_full", k, tag)
                self.fact(f"ttap.{t}.{k}", m)
                self.fact(f"ttap.{t}.{k}.sd", s)
                cells_.append(cell(m, s, n, nd=1))
            rows.append(f"{t} & " + " & ".join(cells_) + " \\\\")
        self._ttap_rows = rows      # written as panel (b) of the sampling-step table

    def table_steps(self):
        rows, csvr = [], []
        base = self.gen("sd21b_512/thrown/full")
        for k in (20, 40, 60, 100):
            setn = "sd21b_512/thrown/full" if k == 60 else f"sd21b_512/thrown/full_k{k}"
            f, g = self.fid(setn), (base if k == 60 else self.gen(setn))
            sec = g.get("sec_per_img_mean")
            self.fact(f"steps.{k}.kid", f.get("kid_x1000"), 1)
            self.fact(f"steps.{k}.kidsd", f.get("kid_sd_x1000"), 1)
            self.fact(f"steps.{k}.clip", f.get("clip_t"))
            self.fact(f"steps.{k}.sec", sec)
            rows.append(f"{k} & {cell(f.get('kid_x1000'), f.get('kid_sd_x1000'), 2, nd=1)} & {cell(f.get('clip_t'))} & {cell(sec)} & {f.get('n_gen', '--')} \\\\")
            csvr.append([k, f.get("kid_x1000"), f.get("kid_sd_x1000"), f.get("clip_t"), sec, f.get("n_gen")])
        tt = getattr(self, "_ttap_rows", [])
        panel = lambda spec, hdr, body: (f"\\begin{{tabular}}[t]{{{spec}}}\n\\toprule\n{hdr}\n\\midrule\n" + "\n".join(body)
                                         + "\n\\bottomrule\n\\end{tabular}")
        cap = ("(a) Effect of the number of sampling steps $K$ on fidelity (KID$\\times$1000 with the s.d. over KID subsets, lower is "
               "better; same prompts and seeds, sampled with the domain adapter) and on the time per image logged while the sets were "
               "generated (prompt encoding, sampling, and VAE decoding on one RTX~4090; Table~\\ref{tab:compute} gives the dedicated "
               "timing). (b) Sensitivity of the full Road-Decoder "
               "to the tap timestep $t_{\\mathrm{tap}}$ (\\%, mean$\\pm$s.d. over three seeds). Both: thrown objects, "
               "SD~2.1-base, $512^2$.")
        self._write("tab_steps", "\\begin{table}[!htbp]\n\\centering\n\\caption{\\rev{" + cap + "}}\n\\label{tab:steps}\\label{tab:ttap}\n"
                    + TABLE_FONT + "\\setlength{\\tabcolsep}{3pt}\n\\revbox{%\n"
                    + panel("@{}rrrrr@{}", "\\multicolumn{5}{@{}l}{(a) Sampling steps} \\\\\n$K$ & KID & CLIP-T & Time (s) & Images \\\\", rows)
                    + "}\\hspace{1.2em}\\revbox{%\n"
                    + panel("@{}rrrr@{}", "\\multicolumn{4}{@{}l}{(b) Tap timestep} \\\\\n$t_{\\mathrm{tap}}$ & IoU & BF & AP \\\\", tt)
                    + "}\n\\end{table}\n")
        self._csv("steps", ["K", "kid_x1000", "kid_sd", "clip_t", "sec_per_image", "n"], csvr)

    # ------------------------------------------------------------------ P4 pilot (validation split, design decision)
    def pilot(self):
        rows = []
        for cat in CATS:
            for dec in ("road_base", "road_full"):
                d = {}
                for p4 in ("vae", "up"):
                    runs = [load(self.res / "decoders_val" / "sd21b_512" / cat / f"{dec}_s{s}_val_p4{p4}.json") for s in (0, 1)]
                    runs = [r for r in runs if r]
                    for k in ("iou", "bf"):
                        d[(p4, k)] = ms([r["metrics"][k] for r in runs])[0]
                    d[(p4, "n")] = runs[0]["n_test"] if runs else None
                for k in ("iou", "bf"):
                    if d[("vae", k)] is not None and d[("up", k)] is not None:
                        self.fact(f"pilot.{cat}.{dec}.{k}", d[("vae", k)] - d[("up", k)], 2, signed=True)
                rows.append([cat, dec, d[("vae", "iou")], d[("up", "iou")], d[("vae", "bf")], d[("up", "bf")], d[("vae", "n")]])
        diffs = []
        for cat in CATS:
            for dec in ("road_base", "road_full"):
                for sd in (0, 1):
                    r = {p4: load(self.res / "decoders_val" / "sd21b_512" / cat / f"{dec}_s{sd}_val_p4{p4}.json") for p4 in ("vae", "up")}
                    if r["vae"] and r["up"]:
                        a, b = r["vae"]["metrics"], r["up"]["metrics"]
                        diffs.append(((a["iou"] - b["iou"]) + (a["bf"] - b["bf"])) / 2)
        if diffs:
            self.fact("pilot.pairs", len(diffs), 0)
            self.fact("pilot.delta", sum(diffs) / len(diffs), 2, signed=True)
            self.fact("pilot.positive", sum(d > 0 for d in diffs), 0)
        if any(r[2] is not None for r in rows):
            self.fact("pilot.nval", next(r[6] for r in rows if r[6]), 0)
            self._csv("p4_pilot", ["cat", "decoder", "iou_vae", "iou_up", "bf_vae", "bf_up", "n_val"], rows)

    # ------------------------------------------------------------------ provenance
    def provenance(self):
        """Every generated set behind a table must come from the current generation protocol (prompts v5 with the
        domain adapter, or the frozen-backbone ablation sets); stale sets are listed and counted. Records of superseded
        pilot runs that no table reads are reported separately."""
        stale, unused = [], []
        for f in sorted((self.res / "gen").glob("*.json")):
            g = load(f) or {}
            name = g.get("set", f.stem.replace("__", "/"))
            if name not in self.used_sets:
                unused.append(name)
                continue
            noad = name.endswith("_noad")
            if ("adapter" not in g) or (not noad and not g.get("adapter")) or (noad and g.get("adapter")):
                stale.append(name)
        self.fact("prov.stale_sets", len(stale), 0)
        self.fact("prov.unused_sets", len(unused), 0)
        if stale:
            print("[aggregate] STALE generated sets behind a table (old protocol):", ", ".join(stale))
        if unused:
            print(f"[aggregate] {len(unused)} generation records of superseded pilot runs are not read by any table")

    # ------------------------------------------------------------------ io
    def _write(self, name, text):
        (self.out / "tables" / f"{name}.tex").write_text(text)

    def _csv(self, name, header, rows):
        with open(self.out / "csv" / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def write_facts(self):
        (self.out / "facts.json").write_text(json.dumps(self.facts, indent=1, sort_keys=True))
        lines = []
        for k in sorted(self.facts):
            v = self.facts[k]
            if v is None or v == "":
                continue
            nd, signed = self.fmt.get(k, (2, False))
            if nd == "str":
                t = str(v)
            elif nd == 0:
                t = f"{int(round(v)):,}"
            else:
                t = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
                if signed:
                    t = t.replace("-", "$-$", 1) if t.startswith("-") else t.replace("+", "$+$", 1)
            lines.append(f"\\factdef{{{k}}}{{{t}}}")
        (self.out / "facts.tex").write_text("\n".join(lines) + "\n")

    def run(self):
        for fn in (self.static, self.table_data, self.table_composition, self.table_masks, self.paired_tests, self.table_label_downstream, self.table_e0,
                   self.table_adapter, self.table_e2, self.table_cost, self.table_e3, self.table_e6, self.table_ttap, self.table_steps,
                   self.pilot, self.ds_res_pilot, self.supp_tables, self.per_sequence, self.summary_ranges, self.provenance):
            try:
                fn()
            except Exception as e:  # partial results: keep going
                print("[aggregate] skipped", fn.__name__, repr(e))
        self.write_facts()
        n = len([v for v in self.facts.values() if v is not None])
        print(f"[aggregate] {n} facts, {len(list((self.out / 'tables').glob('*.tex')))} tables -> {self.out}")


if __name__ == "__main__":
    res = Path(sys.argv[1])
    out = Path(sys.argv[2])
    prompts = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parents[1] / "prompts"
    Agg(res, out, prompts).run()
