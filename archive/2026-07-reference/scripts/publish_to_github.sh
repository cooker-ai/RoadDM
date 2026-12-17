#!/usr/bin/env bash
set -euo pipefail

VISIBILITY="${1:-public}"
OWNER="cooker-ai"
REPO="RoadDM"
TARGET="$OWNER/$REPO"
URL="https://github.com/$TARGET"

command -v git >/dev/null || { echo "git is required"; exit 1; }
command -v gh >/dev/null || {
  echo "GitHub CLI is required. Install gh and run: gh auth login"
  exit 1
}

gh auth status >/dev/null

if [[ ! -d .git ]]; then
  git init
fi

git checkout -B main
git add .
if ! git diff --cached --quiet; then
  git commit -m "Align RoadDM repository with HFA-Mamba academic-code paradigm"
fi

if gh repo view "$TARGET" >/dev/null 2>&1; then
  git remote remove origin >/dev/null 2>&1 || true
  git remote add origin "https://github.com/$TARGET.git"
  git push -u origin main
else
  gh repo create "$TARGET" "--$VISIBILITY" --source=. --remote=origin --push
fi

echo "$URL"
