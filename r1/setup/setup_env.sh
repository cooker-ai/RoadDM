#!/usr/bin/env bash
# Builds the Python environment for the jobs: standalone CPython 3.12 + pinned
# wheels (torch 2.11.0+cu128 ...), every byte fetched through setup/fetch.py (rate-limited).
set -euo pipefail
WORK=${RDM_WORK:?}
CODE=${RDM_CODE:?}
python3 "$CODE/setup/fetch.py" "$CODE/setup/manifest_env.json" "$WORK"

# Python lives in the work folder when the file system accepts symlinks, otherwise in $HOME (fallback)
PYROOT="$WORK/env/py"
if ! ln -sfn /dev/null "$WORK/env/.symtest" 2>/dev/null; then PYROOT="$HOME/.rdm_env/py"; fi
rm -f "$WORK/env/.symtest"
mkdir -p "$WORK/env/bin" "$PYROOT"
tar -xzf "$WORK"/env/dl/uv-x86_64-unknown-linux-gnu.tar.gz -C "$WORK/env/bin" --strip-components=1
if [ ! -x "$PYROOT/bin/python3.12" ]; then
  tar -xzf "$WORK"/env/dl/cpython-3.12.*-install_only.tar.gz -C "$PYROOT" --strip-components=1
fi
export UV_LINK_MODE=copy UV_CACHE_DIR="$WORK/env/uv_cache" UV_NO_PROGRESS=1
"$WORK/env/bin/uv" pip install --python "$PYROOT/bin/python3.12" --break-system-packages \
  --no-index --find-links "$WORK/env/wheels" -r "$CODE/setup/requirements.lock"
echo "$PYROOT/bin/python3.12" > "$WORK/state/PY"
"$PYROOT/bin/python3.12" - <<'EOF'
import torch, diffusers, transformers, segmentation_models_pytorch, cv2, pyarrow
print("ENV_OK torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
      "diffusers", diffusers.__version__, "transformers", transformers.__version__)
EOF
