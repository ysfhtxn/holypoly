#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/bonito:$PWD/diagnostics/v5b_gate_diagnostic:$PWD/diagnostics/v5b_status_diagnostic:$PWD/diagnostics/v5b_network_diagnostic"
case "${1:-}" in
    p0)
        shift
        export CUDA_VISIBLE_DEVICES=""
        exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_status_recovery/calibration.py "$@"
        ;;
    p1|p2)
        set -- all --experiment "$@"
        ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID:?Select one physical GPU}"
exec src/bonito/.venv/bin/python -Bu diagnostics/v5b_status_recovery/study.py "$@"
