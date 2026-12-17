#!/usr/bin/env bash
set -euo pipefail
pytest -q
python roaddm_train.py --config configs/decoder.yaml --smoke-test --steps 1
python roaddm_generate.py \
  --request "a broken traffic cone near the lane center" \
  --category traffic_cones \
  --resolution 768 \
  --plan-only
python roaddm_evaluate.py --demo
