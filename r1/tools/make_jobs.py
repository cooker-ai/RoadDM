#!/usr/bin/env python3
"""Generate jobs/jobs.json for the job runner. Re-run and push to change the plan.

Job fields: id, kind (net|cpu|gpu), cmd (list; {PY} {WORK} {CODE} placeholders),
deps, gpu_gb (gpu jobs), prio (higher first), timeout_h, retries, rev (bump to re-run).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

FETCH = ["python3", "{CODE}/setup/fetch.py"]
MODELS = "{CODE}/setup/manifest_models.json"
DATA = "{CODE}/setup/manifest_data.json"


def J(id, kind, cmd, deps=(), gpu_gb=0, prio=0, timeout_h=12, retries=2, rev=0, **kw):
    d = {"id": id, "kind": kind, "cmd": cmd, "deps": list(deps), "gpu_gb": gpu_gb, "prio": prio,
         "timeout_h": timeout_h, "retries": retries, "rev": rev}
    d.update(kw)
    return d


def phase0():
    jobs = [
        J("upgrade_runner", "cpu", ["bash", "{CODE}/setup/upgrade_runner.sh"], prio=1000, timeout_h=0.2, retries=0),
        J("env", "net", ["bash", "{CODE}/setup/setup_env.sh"], prio=100, timeout_h=4, retries=3),
        J("dl_sd21base", "net", FETCH + [MODELS, "{WORK}", "--only", "sd2-community/stable-diffusion-2-1-base:"], prio=95, timeout_h=4, retries=4),
        J("dl_aux", "net", FETCH + [MODELS, "{WORK}", "--only", "openai/clip-vit-base-patch32:", "smp-hub/resnet34.imagenet:", "inception-2015-12-05"], prio=94, timeout_h=2, retries=4),
        J("dl_passos", "net", FETCH + [DATA, "{WORK}", "--only", "passos"], prio=93, timeout_h=2, retries=4),
        J("dl_crack", "net", FETCH + [DATA, "{WORK}", "--only", "rimvydasrub/crackseg9k:"], prio=92, timeout_h=5, retries=4),
        J("dl_laf", "net", FETCH + [DATA, "{WORK}", "--only", "kumuji/lost_and_found:"], prio=91, timeout_h=6, retries=4),
        J("dl_sd21v", "net", FETCH + [MODELS, "{WORK}", "--only", "sd2-community/stable-diffusion-2-1:"], prio=85, timeout_h=4, retries=4),
        J("dl_sdxl", "net", FETCH + [MODELS, "{WORK}", "--only", "stabilityai/stable-diffusion-xl-base-1.0:", "madebyollin/sdxl-vae-fp16-fix:"], prio=80, timeout_h=8, retries=4),
        J("prep_pothole", "cpu", ["{PY}", "-m", "rdm.prep", "pothole"], deps=["env", "dl_passos"], prio=70, timeout_h=2),
        J("prep_crack", "cpu", ["{PY}", "-m", "rdm.prep", "crack"], deps=["env", "dl_crack"], prio=70, timeout_h=2),
        J("prep_obstacle", "cpu", ["{PY}", "-m", "rdm.prep", "obstacle"], deps=["env", "dl_laf"], prio=70, timeout_h=3),
        # data v3: gantry / ITS highway surveillance cameras (only the selected frames are transferred)
        J("dl_raod_v3", "net", ["{PY}", "-m", "rdm.rangezip", "{CODE}/data_v3/thrown/fetch.json", "{WORK}"], deps=["env"],
          prio=99, timeout_h=4, retries=4),
        J("dl_accid3nd_v3", "net", ["{PY}", "-m", "rdm.rangezip", "{CODE}/data_v3/pedestrian/fetch.json", "{WORK}"], deps=["env"],
          prio=98, timeout_h=4, retries=4),
        J("dl_sam", "net", FETCH + [MODELS, "{WORK}", "--only", "facebook/sam-vit-huge:"], prio=97, timeout_h=4, retries=4),
        J("prep_thrown", "gpu", ["{PY}", "-m", "rdm.prep_v3", "thrown"], deps=["dl_raod_v3", "dl_sam"], gpu_gb=8, prio=96,
          timeout_h=2),
        J("prep_pedestrian", "cpu", ["{PY}", "-m", "rdm.prep_v3", "pedestrian"], deps=["dl_accid3nd_v3"], prio=96, timeout_h=1),
    ]
    return jobs


def main():
    jobs = phase0()
    gates = set()
    try:
        from tools import plan_experiments  # noqa: E402
        jobs += plan_experiments.jobs()
        gates = set(getattr(plan_experiments, "GATES", ()))
    except ImportError:
        pass
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    known = set(ids)
    for j in jobs:
        for d in j["deps"]:
            assert d in known or d in gates, f"{j['id']} depends on unknown {d}"
    out = HERE / "jobs" / "jobs.json"
    held = sum(1 for j in jobs if any(d in gates for d in j["deps"]))
    out.write_text(json.dumps({"version": 1, "gates": sorted(gates), "jobs": jobs}, indent=1))
    print(f"wrote {len(jobs)} jobs -> {out}" + (f" ({held} held by gates {sorted(gates)})" if held else ""))


if __name__ == "__main__":
    main()
