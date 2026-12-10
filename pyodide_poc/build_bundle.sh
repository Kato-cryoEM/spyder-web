#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="pyodide_poc/bundle.zip"
rm -f "$OUT"

# Copy spyder core alongside backend/ in a temp stage
STAGE=$(mktemp -d)
trap "rm -rf $STAGE" EXIT

# backend/ (keep bundled_data — needed by several challenges + the β-gal
# volume loader). Exclude the vite build output `_static/` which isn't
# used by the Pyodide build.
rsync -a --exclude '__pycache__' --exclude '*.pyc' \
  --exclude '_static' \
  backend "$STAGE/"

# spyder core — prefer the sibling copy inside the repo (so CI /
# GitHub Actions work), fall back to the dev-machine absolute path.
if [ -d spyder ]; then
  SPYDER_SRC="spyder"
elif [ -d /Applications/spider/spyder/spyder ]; then
  SPYDER_SRC="/Applications/spider/spyder/spyder"
else
  echo "ERROR: cannot find spyder/ core package." >&2
  exit 1
fi
rsync -a --exclude '__pycache__' --exclude '*.pyc' \
  "$SPYDER_SRC" "$STAGE/"

(cd "$STAGE" && zip -qr "$OLDPWD/$OUT" backend spyder)
echo "Built $OUT"
ls -lh "$OUT"
