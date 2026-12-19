#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/src/bonito"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if [[ -n "${GPU_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_gate_diagnostic/run.py "$@"
