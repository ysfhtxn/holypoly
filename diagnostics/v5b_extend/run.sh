#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/bonito"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
if [[ -n "${GPU_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_extend/extend.py "$@"
