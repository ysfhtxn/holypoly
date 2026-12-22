#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/bonito"
for module in v5b_gate_diagnostic v5b_status_diagnostic v5b_network_diagnostic v5b_status_recovery v5b_status_ablation; do
    export PYTHONPATH="$PYTHONPATH:$PWD/diagnostics/$module"
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-}"
if [[ "${1:-}" == p2 ]]; then export CUDA_VISIBLE_DEVICES=""; fi
exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_stability/stability.py "$@"
