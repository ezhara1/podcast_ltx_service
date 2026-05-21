#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv}"
LTX_REPO_DIR="${LTX_REPO_DIR:-$SCRIPT_DIR/LTX-2}"

python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
python -m pip install -r "$SCRIPT_DIR/requirements.txt"

if [ ! -d "$LTX_REPO_DIR/.git" ]; then
  git clone --depth 1 https://github.com/Lightricks/LTX-Video.git "$LTX_REPO_DIR"
fi

python -m pip install -e "$LTX_REPO_DIR/packages/ltx-core"
python -m pip install -e "$LTX_REPO_DIR/packages/ltx-pipelines"

python "$SCRIPT_DIR/download_assets.py"
exec "$SCRIPT_DIR/run_server.sh"
