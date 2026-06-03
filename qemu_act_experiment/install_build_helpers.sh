#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/proj57-work/proj57"
. .venv/bin/activate

pip install -q ninja

python - <<'PY'
import ninja
print(ninja.BIN_DIR)
PY
