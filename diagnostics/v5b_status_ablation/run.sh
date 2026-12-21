#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/bonito:$PWD/diagnostics/v5b_gate_diagnostic:$PWD/diagnostics/v5b_status_diagnostic:$PWD/diagnostics/v5b_network_diagnostic:$PWD/diagnostics/v5b_status_recovery"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:-}"
if [[ "${1:-}" == p0 ]]; then export CUDA_VISIBLE_DEVICES=""; fi
exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_status_ablation/experiment.py "$@"
