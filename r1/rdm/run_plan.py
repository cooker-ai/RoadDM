"""Run the experiment DAG of the R1 revision on one machine, in dependency order (resumable).

usage: python -m rdm.run_plan [--jobs jobs/jobs.json] [--only REGEX] [--dry]
Each job is the command of jobs/jobs.json ({PY} = this interpreter, {CODE} = repository root,
{WORK} = $RDM_WORK). A job is skipped when RDM_WORK/state/done/<id>.json exists. Network jobs
download the public models and datasets listed in setup/manifest_*.json (rate-limited, checksummed).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "jobs" / "jobs.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    work = Path(os.environ.get("RDM_WORK", str(Path.home() / "rdm_work")))
    state = work / "state" / "done"
    state.mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    jobs = {j["id"]: j for j in json.loads(Path(a.jobs).read_text())["jobs"] if j["id"] != "upgrade_runner"}
    order, seen = [], set()

    def visit(i, stack=()):
        if i in seen:
            return
        if i in stack:
            raise SystemExit(f"cycle at {i}")
        for d in jobs[i].get("deps", []):
            if d in jobs:
                visit(d, stack + (i,))
        seen.add(i)
        order.append(i)

    for i in sorted(jobs, key=lambda k: -int(jobs[k].get("prio", 0))):
        visit(i)
    if a.only:
        keep = {i for i in order if re.search(a.only, i)}
        need = set()

        def deps(i):
            for d in jobs[i].get("deps", []):
                if d in jobs and d not in need:
                    need.add(d)
                    deps(d)
        for i in keep:
            deps(i)
        order = [i for i in order if i in keep or i in need]
    env = dict(os.environ, RDM_WORK=str(work), RDM_CODE=str(ROOT), PYTHONPATH=str(ROOT),
               RDM_RESULTS=os.environ.get("RDM_RESULTS", str(work / "results")))
    for i in order:
        if (state / f"{i}.json").exists():
            continue
        cmd = [c.replace("{PY}", sys.executable).replace("{CODE}", str(ROOT)).replace("{WORK}", str(work)) for c in jobs[i]["cmd"]]
        print(f"[run] {i}: {' '.join(cmd)}", flush=True)
        if a.dry:
            continue
        t0 = time.time()
        with open(work / "logs" / f"{i}.log", "a") as lf:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if rc != 0:
            raise SystemExit(f"job {i} failed (rc={rc}); see {work / 'logs' / (i + '.log')}")
        (state / f"{i}.json").write_text(json.dumps({"id": i, "rc": 0, "sec": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main(sys.argv[1:])
