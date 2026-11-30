#!/usr/bin/env bash
set -euo pipefail
EXPERIMENT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd -- "$EXPERIMENT/.." && pwd)"
cd "$PROJECT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/src:$EXPERIMENT"
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export TMPDIR="$EXPERIMENT/outputs/cache/tmp"
export MPLCONFIGDIR="$EXPERIMENT/outputs/cache/matplotlib"
export RUFF_CACHE_DIR="$EXPERIMENT/outputs/cache/ruff"
if [[ " $* " == *" --run "* && " $* " != *" --dry-run "* ]]; then
  mkdir -p "$TMPDIR"
fi
exec "$PROJECT/src/bonito/.venv/bin/python" -B "$EXPERIMENT/prepare.py" "$@"
