"""Experiment DAG (E0-E6) for the runner. Imported by tools/make_jobs.py."""
from __future__ import annotations

from pathlib import Path

PY = "{PY}"
CATS = ["thrown", "pedestrian"]          # v3: gantry / ITS highway surveillance cameras
ROUTED = [("sd21b", 512), ("sd21v", 768), ("sdxl", 1024)]
OFFROUTE = [("sdxl", 512), ("sdxl", 768), ("sd21v", 1024)]
CELLS = ROUTED + OFFROUTE
SEEDS = [0, 1, 2]
N_SYN = 300
DL = {"sd21b": "dl_sd21base", "sd21v": "dl_sd21v", "sdxl": "dl_sdxl"}
MEM_TAP = {("sd21b", 512): 6, ("sd21v", 768): 7, ("sd21v", 1024): 10, ("sdxl", 512): 9, ("sdxl", 768): 10, ("sdxl", 1024): 14}
MEM_DEC = {512: 6, 768: 8, 1024: 11}
COND_E3 = ["brief", "llm", "llm_schema", "llm_know"]
ROOT = Path(__file__).resolve().parents[1]
# P4 source of the Road-Decoder ('vae': frozen VAE-decoder map fused with the up-sampled stride-8 level;
# 'up': up-sampled stride-8 level only). Decided on the validation split of the labelled set by the
# pilot jobs below (never on the test set); until P4_DECIDED the Road-Decoder jobs wait for it.
P4 = "vae"
P4_DECIDED = True     # 2026-12-16: pilot 8/8 pairs, mean (dIoU+dBF)/2 = +2.62 -> vae
P4_ALT = {"vae": "up", "up": "vae"}[P4]
PILOT_SEEDS = [0, 1]
# prompts v2: the brief requests state the camera of the target dataset and the schema keeps it;
# generation waits for the v2 prompt files (gate 'prompts_v2') and every set made from v1 is regenerated.
PROMPTS_V2 = True
# prompts v4: viewpoint wording that the diffusion models render as an elevated CCTV view along the lanes
# (v3 'overhead gantry' produced nadir views; the '4k' token was rendered as text); generation waits for it.
PROMPTS_V4 = True     # v5 prompts committed (viewpoint lock); generation is further gated per backbone by ADAPTER_OK
# data v3 (owner, 2026-12-16): the target domain is highway surveillance video from gantry-mounted cameras;
# every dataset-dependent job is held until gantry-view datasets and prompts replace the v2 ones.
DATA_V3 = True
# domain adapter (owner, 2026-12-16: generated frames must be indistinguishable from real ones): LoRA fitted per
# backbone on the label frames of both categories (rdm/adapt.py), merged into the U-Net for sampling only;
# the routed 'full' sets are also generated without it (suffix _noad) for the ablation.
ADAPT_MEM = {"sd21b": 12, "sd21v": 16, "sdxl": 24}
# phase 2 (owner's GPUs are shared with resident services): the off-route cells, the seeds 1-2 of the routed E2 decoders,
# the P4-source and t_tap ablations, the sampling-step sweep and the cost profile wait until the critical path of the
# main tables (E1, routed generation, labels, E0/E3/E4/adapter downstream) has run
PHASE2 = True
# 2026-12-17: at 512^2 the real-only pedestrian U-Net reaches 1.8 IoU (people in the test sequences are a few pixels);
# the downstream resolution is fixed after a pilot (R300 at 768^2 and 1024^2, both categories, three seeds)
# 2026-12-17 (red-team round 1): the downstream protocol choices are fixed on VALIDATION frames (training-pool frames
# outside the label set, rdm.downstream.val_ids), never on the test split; the earlier test-based pilots are superseded.
#   resolution rule: highest mean validation IoU of the real-only U-Net (R300, three seeds) over both categories, batch 8 at
#                    every resolution; a difference below 1 point goes to the lower resolution.
#   empty-pair rule: keep all generated pairs unless the pairs with a non-empty mask beat both all pairs and a random subset
#                    of the same size by at least 1 point (mean over the two pilot sets, three seeds).
DS_RES_DECIDED = True          # 2026-12-17 validation pilot (mean IoU over both categories, 3 seeds): 512: 59.92, 768: 62.10,
                               # 1024: 62.33 -> 1024 leads by 0.23 < 1 point -> 768^2 (the size the downstream runs use)
DS_FILTER_DECIDED = True       # 2026-12-17 validation pilot (mean of both pilot sets, 3 seeds): all 35.66, non-empty 33.21,
                               # random same-size 28.60 -> non-empty does not beat all by 1 point -> all pairs are kept
# generation with an adapter waits until its before/after sample sheet (RESULTS/adapters/<bb>_samples.jpg) is checked
ADAPTER_OK = {"sd21b": True, "sd21v": True, "sdxl": True}   # sheets checked: sd21b 21:13, sd21v 21:28, sdxl 22:40
GATES = ([] if P4_DECIDED else ["p4_decided"]) + ([] if PROMPTS_V2 else ["prompts_v2"]) + ([] if DATA_V3 else ["data_v3"]) + \
    ([] if PROMPTS_V4 else ["prompts_v4"]) + [f"adapter_ok_{b}" for b, ok in ADAPTER_OK.items() if not ok] + \
    ([] if PHASE2 else ["phase2"]) + ([] if DS_RES_DECIDED else ["ds_res_decided"]) + ([] if DS_FILTER_DECIDED else ["ds_filter_decided"])


def ram_gb(id, kind):
    """Host (WSL) memory a job may hold, for the runner's RAM admission check: proportional set sizes measured on N2
    (decoders 8.2 / 15.9 / 24.9 GB at 512^2 / 768^2 / 1024^2 with their preloaded feature caches; generation, label and
    downstream jobs 1.5-2 GB) plus head-room for loading the fp16 weights into host memory."""
    if kind != "gpu":
        return 4
    res = 1024 if "_1024" in id else 768 if "_768" in id else 512
    if id.startswith(("dec_", "p4pilot", "pilot_")):
        return {512: 10, 768: 18, 1024: 28}[res]
    if id.startswith(("ds_", "dspilot_")):
        return 3
    if id.startswith(("fid_", "agree_")):
        return 4
    return 8 if "sdxl" in id else 5


def J(id, kind, cmd, deps=(), gpu_gb=0, prio=0, timeout_h=8, retries=2, rev=0, exclusive=False):
    j = {"id": id, "kind": kind, "cmd": cmd, "deps": list(deps), "gpu_gb": gpu_gb, "ram_gb": ram_gb(id, kind),
         "prio": prio, "timeout_h": timeout_h, "retries": retries, "rev": rev}
    if exclusive:
        j["exclusive"] = True
    return j


def cell(bb, res):
    return f"{bb}_{res}"


def prompts_ready(cat, cond):
    return (ROOT / "prompts" / f"{cat}_{cond}.json").exists()


def jobs():
    js = []
    prep = {c: f"prep_{c}" for c in CATS}
    # ---- GPU smoke test gates the heavy work
    js.append(J("smoke", "gpu", ["bash", "{CODE}/setup/smoke.sh"], ["env", "dl_sd21base", "dl_aux", "prep_pothole"],
                gpu_gb=8, prio=99, timeout_h=1, retries=1))
    # ---- feature caches (label + test sets) for every cell x category; rev 1 adds the z0 files
    for bb, res in CELLS:
        for c in CATS:
            js.append(J(f"cache_{cell(bb, res)}_{c}", "gpu", [PY, "-m", "rdm.cache", "--bb", bb, "--res", str(res), "--cats", c],
                        ["smoke", DL[bb], prep[c]], gpu_gb=MEM_TAP[(bb, res)], prio=89 if (bb, res) in ROUTED else 70, timeout_h=6,
                        rev=1))
    for t in (100, 300):
        js.append(J(f"cache_sd21b_512_thrown_t{t}", "gpu", [PY, "-m", "rdm.cache", "--bb", "sd21b", "--res", "512", "--cats", "thrown", "--t", str(t)],
                    ["smoke", prep["thrown"]], gpu_gb=6, prio=40, rev=1))

    # ---- P4 pilot: Road-Decoder with each P4 source on the validation split (labelled set minus 50)
    pilots = []
    for c in CATS:
        for v in ("road_base", "road_full"):
            for p4 in ("vae", "up"):
                for s in PILOT_SEEDS:
                    jid = f"pilot_{c}_{v}_p4{p4}_s{s}"
                    pilots.append(jid)
                    js.append(J(jid, "gpu", [PY, "-m", "rdm.train_decoder", "--bb", "sd21b", "--res", "512", "--cat", c, "--dec", v,
                                             "--seed", str(s), "--p4", p4, "--val", "--tag", f"val_p4{p4}"],
                                [f"cache_sd21b_512_{c}"], gpu_gb=MEM_DEC[512], prio=95, timeout_h=3))
    gate = [g for g in GATES if g == "p4_decided"]
    pgate = [g for g in GATES if g in ("prompts_v2", "prompts_v4")]

    def dec_job(bb, res, c, dec, seed, prio, save=False, t=None, p4=None):
        tag = f"_t{t}" if t else ""
        cmd = [PY, "-m", "rdm.train_decoder", "--bb", bb, "--res", str(res), "--cat", c, "--dec", dec, "--seed", str(seed)]
        dep = f"cache_{cell(bb, res)}_{c}"
        deps, rev = [dep], 1                      # rev 1: per-image TP/FP/FN stored, P4 option
        if dec.startswith("road"):
            p4 = p4 or P4
            cmd += ["--p4", p4]
            deps += gate
            if p4 != P4:
                tag += f"_p4{p4}"
        if t:
            cmd += ["--t", str(t)]
            dep = f"cache_sd21b_512_thrown_t{t}"
            deps[0] = dep
        if tag:
            cmd += ["--tag", tag.lstrip("_")]
        if save:
            cmd.append("--save")
        if dec == "road_full" and seed == 0 and not tag:
            prio = max(prio, 88)                  # labels every generated set of its cell: on the critical path
        return J(f"dec_{cell(bb, res)}_{c}_{dec}_s{seed}{tag}", "gpu", cmd, deps, gpu_gb=MEM_DEC[res], prio=prio, timeout_h=4, rev=rev)

    # ---- E1 (2x2 DFPQ x HRCA) and E4 label branches at the 512 branch
    for c in CATS:
        for s in SEEDS:
            for v in ("road_base", "road_dfpq", "road_hrca", "road_full"):
                js.append(dec_job("sd21b", 512, c, v, s, 85, save=(s == 0 and v == "road_full")))
            for v in ("road_base", "road_full"):           # P4-source ablation (the alternative source)
                js.append(dec_job("sd21b", 512, c, v, s, 45, p4=P4_ALT))
            for v in ("datasetdm", "firedm"):
                js.append(dec_job("sd21b", 512, c, v, s, 80, save=(s == 0)))
        js.append(dec_job("sd21b", 512, c, "diffumask", 0, 80, save=True))
    for t in (100, 300):
        for s in SEEDS:
            js.append(dec_job("sd21b", 512, "thrown", "road_full", s, 35, t=t))
    # ---- E2: label branch per cell (routed + off-route)
    for bb, res in CELLS:
        if (bb, res) == ("sd21b", 512):
            continue
        for c in CATS:
            for s in SEEDS:
                js.append(dec_job(bb, res, c, "road_full", s, 60, save=(s == 0)))

    # ---- domain adapters (one per backbone, fitted at its native resolution)
    for bb in DL:
        js.append(J(f"adapt_{bb}", "gpu", [PY, "-m", "rdm.adapt", "--bb", bb], ["smoke", DL[bb], prep["thrown"], prep["pedestrian"]],
                    gpu_gb=ADAPT_MEM[bb], prio=98, timeout_h=5, retries=1))

    # ---- generation (needs committed prompt files); rev 3 = prompts v5 + domain adapter
    def gen_job(bb, res, c, cond, prio, noad=False):
        cmd = [PY, "-m", "rdm.generate", "--bb", bb, "--res", str(res), "--cat", c, "--pvar", cond, "--n", str(N_SYN)]
        deps = ["smoke", DL[bb]] + pgate
        if noad:
            cmd += ["--adapter", "off", "--tag", "_noad"]
        else:
            deps.append(f"adapt_{bb}")
            if not ADAPTER_OK[bb]:
                deps.append(f"adapter_ok_{bb}")
        return J(f"gen_{cell(bb, res)}_{c}_{cond}{'_noad' if noad else ''}", "gpu", cmd, deps, gpu_gb=MEM_TAP[(bb, res)] + 2,
                 prio=prio, timeout_h=12, rev=3)

    def label_job(bb, res, c, cond, dec, prio):
        setn = f"{cell(bb, res)}/{c}/{cond}"
        return J(f"label_{cell(bb, res)}_{c}_{cond}_{dec}", "gpu", [PY, "-m", "rdm.label", "--set", setn, "--dec", dec],
                 [f"gen_{cell(bb, res)}_{c}_{cond}", f"dec_{cell(bb, res)}_{c}_{dec}"], gpu_gb=MEM_TAP[(bb, res)], prio=prio,
                 timeout_h=4, rev=3)

    def fid_job(bb, res, c, cond, prio):
        setn = f"{cell(bb, res)}/{c}/{cond}"
        return J(f"fid_{cell(bb, res)}_{c}_{cond}", "gpu", [PY, "-m", "rdm.fidelity", "--set", setn],
                 [f"gen_{cell(bb, res)}_{c}_{cond}", prep[c]], gpu_gb=4, prio=prio, timeout_h=2, rev=6)

    # ---- protocol pilots on validation frames (see the decision rules at the top)
    for c in CATS:
        for res in (512, 768, 1024):
            for s in range(3):
                js.append(J(f"dsval_{c}_R300_r{res}_s{s}", "gpu",
                            [PY, "-m", "rdm.downstream", "--cat", c, "--name", f"R300_r{res}val", "--seed", str(s), "--real", "300",
                             "--res", str(res), "--eval", "val"],
                            [prep[c], "smoke"], gpu_gb=16 if res == 1024 else 8, prio=105, timeout_h=3))
    for c, bb, res, n_ne in (("thrown", "sd21b", 512, 170), ("pedestrian", "sd21v", 768, 192)):
        spec = f"{cell(bb, res)}/{c}/full:road_full_s0:300"
        for v, extra in (("all", []), ("nonempty", ["--nonempty"]), ("random", ["--subsample", str(n_ne)])):
            for s in range(3):
                js.append(J(f"dsval_{c}_S_{cell(bb, res)}_{v}_s{s}", "gpu",
                            [PY, "-m", "rdm.downstream", "--cat", c, "--name", f"S_{cell(bb, res)}_{v}_val", "--seed", str(s),
                             "--syn", spec, "--eval", "val"] + extra,
                            [f"label_{cell(bb, res)}_{c}_full_road_full_s0", prep[c], "smoke"], gpu_gb=8, prio=104, timeout_h=3))

    def ds_job(c, name, real=0, syn=(), seed=0, deps=(), prio=50, save=False):
        cmd = [PY, "-m", "rdm.downstream", "--cat", c, "--name", name, "--seed", str(seed)]
        deps = list(deps) + ([] if DS_RES_DECIDED else ["ds_res_decided"]) + ([] if DS_FILTER_DECIDED or not syn else ["ds_filter_decided"])
        if real:
            cmd += ["--real", str(real)]
        for sp in syn:
            cmd += ["--syn", sp]
        return J(f"ds_{c}_{name}_s{seed}", "gpu", cmd, deps, gpu_gb=7, prio=prio, timeout_h=3, rev=5 if syn else 4)   # rev 4/5: 768^2

    for c in CATS:
        if not prompts_ready(c, "full"):
            continue
        # RoadDM sets: routed cells with their domain adapters (E0, E4, E5, E6, adapter study)
        for bb, res in ROUTED:
            js.append(gen_job(bb, res, c, "full", 87))
            js.append(label_job(bb, res, c, "full", "road_full_s0", 87))
            js.append(fid_job(bb, res, c, "full", 82))
        # E2 (backbone x resolution x routing) on the frozen backbones of all six cells, so that no cell samples with an
        # adapter fitted at another resolution; the routed frozen sets are also the adapter-study controls
        for bb, res in CELLS:
            pr = 86 if (bb, res) in ROUTED else 66
            js.append(gen_job(bb, res, c, "full", pr, noad=True))
            js.append(label_job(bb, res, c, "full_noad", "road_full_s0", pr))
            js.append(fid_job(bb, res, c, "full_noad", pr - 2))
        # memorisation check of the adapter study: real-frame NN references and contact sheets of the nearest pairs
        js.append(J(f"nnref_{c}", "gpu", [PY, "-m", "rdm.nnref", "--cat", c],
                    [f"gen_{cell(bb, res)}_{c}_full{t}" for bb, res in ROUTED for t in ("", "_noad")] + [prep[c]],
                    gpu_gb=4, prio=81, timeout_h=2))
        # E4: other label branches on the same 512 images
        for dec in ("datasetdm_s0", "firedm_s0", "diffumask_s0"):
            js.append(label_job("sd21b", 512, c, "full", dec, 70))
        # E3: prompt conditions at the 512 branch on the frozen backbone (the adapter's captions resemble the brief
        # request, so sampling with it would confound the prompt comparison); 'full' is the frozen routed set above
        for cond in COND_E3:
            if prompts_ready(c, cond):
                js.append(gen_job("sd21b", 512, c, cond, 68, noad=True))
                js.append(label_job("sd21b", 512, c, f"{cond}_noad", "road_full_s0", 66))
                js.append(fid_job("sd21b", 512, c, f"{cond}_noad", 62))

        def syn(bb, res, cond="full", dec="road_full_s0", n=N_SYN):
            return f"{cell(bb, res)}/{c}/{cond}:{dec}:{n}"

        def lab(bb, res, cond="full", dec="road_full_s0"):
            return f"label_{cell(bb, res)}_{c}_{cond}_{dec}"

        for s in SEEDS:
            # E0: real vs synthetic vs both (matched sizes), routed sets
            js.append(ds_job(c, "R300", real=300, seed=s, deps=[prep[c], "smoke"], prio=72))
            for bb, res in ROUTED:
                js.append(ds_job(c, f"S{res}", syn=[syn(bb, res)], seed=s, deps=[lab(bb, res)], prio=58))
            js.append(ds_job(c, "S900", syn=[syn(bb, res) for bb, res in ROUTED], seed=s,
                             deps=[lab(bb, res) for bb, res in ROUTED], prio=52))
            js.append(ds_job(c, "R300+S1024", real=300, syn=[syn("sdxl", 1024)], seed=s, deps=[lab("sdxl", 1024)], prio=52))
            js.append(ds_job(c, "R300+S900", real=300, syn=[syn(bb, res) for bb, res in ROUTED], seed=s,
                             deps=[lab(bb, res) for bb, res in ROUTED], prio=52))
            js.append(ds_job(c, "R300+S512", real=300, syn=[syn("sd21b", 512)], seed=s, deps=[lab("sd21b", 512)], prio=56))
            js.append(ds_job(c, "R300+S768", real=300, syn=[syn("sd21v", 768)], seed=s, deps=[lab("sd21v", 768)], prio=55))
            # adapter ablation
            js.append(ds_job(c, "S900_noad", syn=[syn(bb, res, cond="full_noad") for bb, res in ROUTED], seed=s,
                             deps=[lab(bb, res, cond="full_noad") for bb, res in ROUTED], prio=50))
            js.append(ds_job(c, "R300+S900_noad", real=300, syn=[syn(bb, res, cond="full_noad") for bb, res in ROUTED], seed=s,
                             deps=[lab(bb, res, cond="full_noad") for bb, res in ROUTED], prio=50))
            # E2: every cell on its frozen backbone
            for bb, res in CELLS:
                js.append(ds_job(c, f"S_{bb}_{res}_noad", syn=[syn(bb, res, cond="full_noad")], seed=s,
                                 deps=[lab(bb, res, cond="full_noad")], prio=48))
            # E3: prompt conditions on the frozen 512 branch ('full' = S_sd21b_512_noad)
            for cond in COND_E3:
                if prompts_ready(c, cond):
                    js.append(ds_job(c, f"S512_{cond}_noad", syn=[syn("sd21b", 512, cond=f"{cond}_noad")], seed=s,
                                     deps=[lab("sd21b", 512, cond=f"{cond}_noad")], prio=54))
            # E4: label branches
            for dec in ("datasetdm_s0", "firedm_s0", "diffumask_s0"):
                js.append(ds_job(c, f"S512_{dec.rsplit('_s', 1)[0]}", syn=[syn("sd21b", 512, dec=dec)], seed=s,
                                 deps=[lab("sd21b", 512, dec=dec)], prio=54))
        # E6: independent real-trained reference segmenter on generated images
        js.append(J(f"agree_{c}", "gpu", [PY, "-m", "rdm.agreement", "--cat", c], [lab("sd21b", 512), prep[c], "smoke"],
                    gpu_gb=5, prio=50, timeout_h=3, rev=3))
    # ---- qualitative packs and the sampling-steps sweep (KID / CLIP-T)
    for c in CATS:
        if not prompts_ready(c, "full"):
            continue
        # packs for the figures (Road-Decoder masks only, so they do not wait for the other label branches)
        for bb, res in ROUTED:
            setn = f"{cell(bb, res)}/{c}/full"
            js.append(J(f"qual_{cell(bb, res)}_{c}", "cpu", [PY, "-m", "rdm.export_qual", "--set", setn, "--decs", "road_full_s0"],
                        [f"label_{cell(bb, res)}_{c}_full_road_full_s0"], prio=99, timeout_h=1, rev=4))   # rev 4: indices from files
            if (bb, res) == ("sd21b", 512):   # masks of the alternative label branches on the same images (released, not plotted)
                alt = ["datasetdm_s0", "firedm_s0", "diffumask_s0"]
                js.append(J(f"qual_{cell(bb, res)}_{c}_alt", "cpu", [PY, "-m", "rdm.export_qual", "--set", setn, "--decs", *alt],
                            [f"label_{cell(bb, res)}_{c}_full_{d}" for d in alt], prio=40, timeout_h=1))
        for bb, res in CELLS:
            js.append(J(f"qual_{cell(bb, res)}_{c}_noad", "cpu",
                        [PY, "-m", "rdm.export_qual", "--set", f"{cell(bb, res)}/{c}/full_noad", "--decs", "road_full_s0"],
                        [f"label_{cell(bb, res)}_{c}_full_noad_road_full_s0"], prio=99 if (bb, res) in ROUTED else 40, timeout_h=1,
                        rev=1))
    if prompts_ready("thrown", "full"):
        for k in (20, 40, 100):
            js.append(J(f"gen_steps_k{k}", "gpu", [PY, "-m", "rdm.generate", "--bb", "sd21b", "--res", "512", "--cat", "thrown",
                                                   "--pvar", "full", "--n", "150", "--steps", str(k), "--tag", f"_k{k}"],
                        ["smoke", "dl_sd21base", "adapt_sd21b"] + pgate + ([] if ADAPTER_OK["sd21b"] else ["adapter_ok_sd21b"]),
                        gpu_gb=8, prio=42, timeout_h=6, rev=3))
            js.append(J(f"fid_steps_k{k}", "gpu", [PY, "-m", "rdm.fidelity", "--set", f"sd21b_512/thrown/full_k{k}"],
                        [f"gen_steps_k{k}", "prep_thrown"], gpu_gb=4, prio=41, timeout_h=2, rev=6))
    js.append(J("cost_profile", "gpu", [PY, "-m", "rdm.profile"], ["smoke", "dl_sd21v", "dl_sdxl"] +
                [f"dec_{cell(bb, res)}_thrown_road_full_s0" for bb, res in CELLS], gpu_gb=14, prio=45, timeout_h=3, rev=3,
                exclusive=True))
    # early visual check of the generated viewpoint (contact sheets of the first images of each full set)
    js.append(J("probe_viewpoint", "gpu", [PY, "-m", "rdm.probe_prompts"], ["smoke", "dl_sd21base", "dl_sd21v", "dl_sdxl"],
                gpu_gb=16, prio=100, timeout_h=1))
    js.append(J("probe_viewpoint2", "gpu", [PY, "-m", "rdm.probe_prompts", "--round2"], ["smoke", "dl_sd21base", "dl_sd21v", "dl_sdxl"],
                gpu_gb=16, prio=100, timeout_h=1))
    js.append(J("fix_results_1", "cpu", ["bash", "{CODE}/setup/fix_results.sh"], [], prio=101, timeout_h=0.2, retries=0))
    js.append(J("diag_sched_1", "cpu", ["bash", "{CODE}/tools/diag_sched.sh", "cache_sd21b_512_thrown"], [], prio=100, timeout_h=0.1,
                retries=0))
    js.append(J("probe_preview", "gpu", [PY, "-m", "rdm.probe_prompts", "--preview"], ["smoke", "dl_sd21base", "dl_sd21v", "dl_sdxl"],
                gpu_gb=16, prio=100, timeout_h=1))
    js.append(J("probe_lock", "gpu", [PY, "-m", "rdm.probe_prompts", "--round4"], ["smoke", "dl_sd21base", "dl_sd21v", "dl_sdxl"],
                gpu_gb=16, prio=100, timeout_h=1))
    for bb, res in CELLS:
        for tag in (("full", "full_noad") if (bb, res) in ROUTED else ("full_noad",)):
            sets = [f"{cell(bb, res)}/{c}/{tag}" for c in CATS if prompts_ready(c, "full")]
            if sets:
                js.append(J(f"peek_{cell(bb, res)}{'_noad' if tag == 'full_noad' else ''}", "cpu", [PY, "-m", "rdm.peek", *sets],
                            [f"gen_{cell(bb, res)}_{c}_{tag}" for c in CATS if prompts_ready(c, "full")], prio=99, timeout_h=0.2,
                            rev=2))
    if not DATA_V3:
        for j in js:
            j["deps"].append("data_v3")
    if not PHASE2:
        import re
        for j in js:
            jid = j["id"]
            if (re.search(r"_(sdxl_512|sdxl_768|sd21v_1024)(_|$)", jid) or re.match(r"dec_(sd21v_768|sdxl_1024)_\w+_road_full_s[12]$", jid)
                    or jid.endswith("_p4up") or re.search(r"_t(100|300)$", jid) or jid.startswith(("gen_steps_", "fid_steps_"))
                    or jid == "cost_profile"):
                j["deps"].append("phase2")
    return js
