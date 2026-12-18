#!/usr/bin/env bash
set -euo pipefail
EXPERIMENT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd -- "$EXPERIMENT/../.." && pwd)"
cd "$PROJECT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/src"
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$EXPERIMENT/outputs/cache/matplotlib"
export TMPDIR="$EXPERIMENT/outputs/cache/tmp"
mkdir -p "$TMPDIR"
"$PROJECT/src/bonito/.venv/bin/python" -B "$EXPERIMENT/audit.py" "$@"
