#!/usr/bin/env bash
# GPU smoke test: every stage once at tiny scale (fails fast before heavy jobs start).
set -euo pipefail
PY=$(cat "$RDM_WORK/state/PY")
export RDM_RESULTS="$RDM_RESULTS/smoke"
cd "$RDM_CODE"
"$PY" - <<'EOF'
import torch, json
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
EOF
"$PY" -m rdm.cache --bb sd21b --res 512 --cats pothole --limit 8
"$PY" -m rdm.train_decoder --bb sd21b --res 512 --cat pothole --dec road_full --iters 30 --n-label 8 --n-test 8 --save
"$PY" -m rdm.train_decoder --bb sd21b --res 512 --cat pothole --dec datasetdm --iters 10 --n-label 8 --n-test 8
"$PY" -m rdm.train_decoder --bb sd21b --res 512 --cat pothole --dec firedm --iters 10 --n-label 8 --n-test 8
"$PY" -m rdm.generate --bb sd21b --res 512 --cat pothole --pvar smoke --n 2 --steps 10
"$PY" -m rdm.label --set sd21b_512/pothole/smoke --dec road_full_s0
"$PY" -m rdm.downstream --cat pothole --real 8 --syn sd21b_512/pothole/smoke:road_full_s0:2 --iters 30 --n-test 8 --name smoke
"$PY" -m rdm.fidelity --set sd21b_512/pothole/smoke
rm -rf "$RDM_WORK/cache/sd21b_512_t1/pothole" "$RDM_WORK/artifacts/decoders/sd21b_512/pothole" "$RDM_WORK/artifacts/gen/sd21b_512/pothole/smoke" "$RDM_WORK/artifacts/labels/sd21b_512/pothole/smoke"
echo SMOKE_OK
