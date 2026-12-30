#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/bonito"
for module in v5s_gate_trajectory v5r_gate_structure v5q_adaptive_gate v5p_gate_phase v5o_gate_transfer v5n_frozen_rate v5m_t1_rate v5l_t1_residual v5k_duration_pairs v5j_length_transfer v5i_speed_layers v5h_duration_response v5g_duration_controls v5f_length_saturation v5e_gate_mechanism v5d_controls v5c_length_generalization v5c_length_ceiling v5c_gate_validation v5c_gate_readout v5c_gate_saturation v5c_gate_transition v5c_gate_duration v5c_gate_specificity v5c_gate_window v5c_prefix_suppression v5c_gate_closure v5c_gate_phase v5c_trajectory v5c_mechanism v5b_gate_cap v5b_gate_plateau v5b_boundary_audit \
    v5b_speed_validation v5b_speed_limits v5b_gate_transfer v5b_gate_context \
    v5b_gate_physics v5b_block1 v5b_tcn_probe v5b_gate_dependence \
    v5b_gate_diagnostic v5b_length_mechanism v5b_length_followup \
    v5b_status_recovery v5b_status_diagnostic v5b_length_limits; do
    export PYTHONPATH="$PYTHONPATH:$PWD/diagnostics/$module"
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-}"
exec src/bonito/.venv/bin/python -Bu diagnostics/v5s_gate_trajectory/experiment_s.py "$@"
