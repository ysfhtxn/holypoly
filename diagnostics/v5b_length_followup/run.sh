#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONPATH="$PWD/src:$PWD/src/bonito:$PWD/diagnostics/v5b_gate_diagnostic:$PWD/diagnostics/v5b_length_mechanism"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-}"
exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_length_followup/followup.py "$@"
