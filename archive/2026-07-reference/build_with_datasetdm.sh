#!/usr/bin/env bash
# =============================================================================
# build_with_datasetdm.sh
#
# Produces a complete RoadDM research tree by integrating this additive overlay
# with the public DatasetDM source. RoadDM modules are self-contained and no
# DatasetDM Python source file is patched.
#
# Usage:
#   bash build_with_datasetdm.sh [DATASETDM_REPO_URL] [GIT_REF]
#
# Env:
#   BUILD_DIR   output directory (default: ./RoadDM-build)
# =============================================================================
set -euo pipefail

REPO_URL="${1:-https://github.com/showlab/DatasetDM.git}"
GIT_REF="${2:-main}"
OVERLAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-./RoadDM-build}"

echo "==> [1/4] Cloning DatasetDM base ($GIT_REF) -> $BUILD_DIR"
rm -rf "$BUILD_DIR"
git clone --depth 1 --branch "$GIT_REF" "$REPO_URL" "$BUILD_DIR"

echo "==> [2/4] Overlaying RoadDM files (additive; no upstream code patch)"
if [[ -f "$BUILD_DIR/README.md" ]]; then
  cp "$BUILD_DIR/README.md" "$BUILD_DIR/README_DATASETDM.md"
fi

cp -r "$OVERLAY_DIR/roaddm" "$BUILD_DIR/roaddm"
cp -r "$OVERLAY_DIR/configs" "$BUILD_DIR/configs_roaddm"
cp -r "$OVERLAY_DIR/docs" "$BUILD_DIR/docs_roaddm"
cp -r "$OVERLAY_DIR/asserts" "$BUILD_DIR/asserts_roaddm"
cp -r "$OVERLAY_DIR/tests" "$BUILD_DIR/tests_roaddm"
cp -r "$OVERLAY_DIR/examples" "$BUILD_DIR/examples_roaddm"
cp "$OVERLAY_DIR/roaddm_train.py" "$BUILD_DIR/roaddm_train.py"
cp "$OVERLAY_DIR/roaddm_generate.py" "$BUILD_DIR/roaddm_generate.py"
cp "$OVERLAY_DIR/roaddm_evaluate.py" "$BUILD_DIR/roaddm_evaluate.py"
cp "$OVERLAY_DIR/README.md" "$BUILD_DIR/README.md"
cp "$OVERLAY_DIR/README_zh-CN.md" "$BUILD_DIR/README_zh-CN.md"
cp "$OVERLAY_DIR/SETUP.md" "$BUILD_DIR/SETUP_ROADDM.md"
cp "$OVERLAY_DIR/pyproject.toml" "$BUILD_DIR/pyproject.toml"
cp "$OVERLAY_DIR/LICENSE" "$BUILD_DIR/LICENSE_ROADDM"
cp "$OVERLAY_DIR/THIRD_PARTY.md" "$BUILD_DIR/THIRD_PARTY_ROADDM.md"

echo "==> [3/4] Sanity check"
test -f "$BUILD_DIR/roaddm/decoder.py"
test -f "$BUILD_DIR/roaddm/attention.py"
test -f "$BUILD_DIR/configs_roaddm/decoder.yaml"
echo "    RoadDM overlay files are in place"

echo "==> [4/4] Done"
cat <<'NEXT'

    cd RoadDM-build
    pip install -e ".[dev]"
    pytest tests_roaddm -q

    # inspect a 1024-resolution plan:
    python roaddm_generate.py \
      --request "a shallow alligator-cracked pothole" \
      --category pavement_pothole \
      --resolution 1024 \
      --plan-only
NEXT
