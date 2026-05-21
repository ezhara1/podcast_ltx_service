#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PODCAST_LTX_ROOT:-$SCRIPT_DIR}"
MODEL_ROOT="${PODCAST_LTX_MODEL_ROOT:-$PROJECT_ROOT/models}"

export PODCAST_LTX_ROOT="$PROJECT_ROOT"
export PODCAST_LTX_MODEL_ROOT="$MODEL_ROOT"
export GEMMA_ROOT="${GEMMA_ROOT:-$MODEL_ROOT/gemma-3-12b-it-qat-q4_0-unquantized}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"

exec python "$PROJECT_ROOT/server.py"
