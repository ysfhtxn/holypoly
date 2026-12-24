#!/usr/bin/env bash
# Submit via LSF on a compute node. GPU_ID is only for a confirmed exclusive node.
set -euo pipefail
: "${LSB_JOBID:?Submit through bsub}"
cd "${PROJECT_ROOT:-$HOME/workspace/holypoly}"
work="${HOLYPOLY_WORK_ROOT:-$HOME/holypoly_work}"
data="${HOLYPOLY_DATA_ROOT:-$HOME/holypoly_data/fixed_len_data}"
model="${HOLYPOLY_BONITO_MODEL:-$HOME/holypoly_models/dna_r10.4.1_e8.2_400bps_sup@v5.2.0}"
export HOLYPOLY_WORK_ROOT="$work" HOLYPOLY_DATA_ROOT="$data" HOLYPOLY_BONITO_MODEL="$model"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4
export PATH="$HOME/.local/bin:$PATH"
base=metadata/head-free-platform-qc-final5000-20261119-000951
out="${BFS_DATASET:-metadata/bfs-final5000}"
py=src/bonito/.venv/bin/python
case "${1:-}" in
  setup)
    uv sync --frozen --python 3.11
    if [[ ! -x "$py" ]]; then uv venv --python 3.11 src/bonito/.venv; fi
    uv pip install --python "$py" --index https://download.pytorch.org/whl/cu126 \
      ./src/bonito pyyaml 'torch==2.9.1+cu126'
    uv pip check --python "$py"
    ;;
  prepare)
    .venv/bin/python -m holypoly.datasets.prepare_bfs --data "$data" --work "$work" \
      --model "$model" --dataset "$base" --speed "$base-gated-speed-20261126-225112" --out "$out"
    ;;
  check|train)
    gpu="${CUDA_VISIBLE_DEVICES-${GPU_ID:-}}"
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
      echo 'Need exactly one numeric CUDA_VISIBLE_DEVICES from LSF or GPU_ID on an exclusive node.' >&2
      exit 2
    fi
    export GPU_ID="$gpu" CUDA_VISIBLE_DEVICES="$gpu"
    export BATCH_SIZE="${BATCH_SIZE:-4}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
    export EPOCHS="${EPOCHS:-1}" EXPERIMENT_ID="${EXPERIMENT_ID:-bfs-$LSB_JOBID}"
    args=(--dataset-dir "$out" "$work/$out/bfs.yaml")
    if [[ "$1" == check ]]; then
      bash scripts/run_joint_training.sh "${args[@]}" --dry-run
      "$py" - "$model" "$work/$out" <<'PY'
import csv
import sys
from pathlib import Path
import torch
import pod5
from holypoly.models.model import load_bonito_v5_model

if torch.cuda.device_count() != 1:
    raise RuntimeError("Expected one visible GPU")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
with (Path(sys.argv[2]) / "head_free_qc/length/manifest.tsv").open() as stream:
    row = next(csv.DictReader(stream, delimiter="\t"))
with pod5.Reader(row["pod5_path"]) as reader:
    read = next(reader.reads(selection=[row["read_id"]]))
    if len(read.signal) != int(row["raw_signal_length"]):
        raise ValueError("POD5 raw signal length mismatch")
print("One POD5 read OK")
torch.manual_seed(20260923)
device = "cuda:0"
model = load_bonito_v5_model(Path(sys.argv[1]), device=device)
model.requires_grad_(False)
# Single synthetic signal [batch, channel, raw samples]. No optimizer update.
x = torch.randn(1, 1, 2400, device=device, requires_grad=True)
targets = torch.randint(1, 5, (1, 120), device=device)
loss = model.loss(model(x).float().contiguous(), targets, torch.tensor([120], device=device))
loss.backward()
if not torch.isfinite(loss) or x.grad is None or not torch.isfinite(x.grad).all():
    raise RuntimeError("Nonfinite CRF loss or invalid gradient")
print("Bonito CRF forward/backward OK")
PY
    else
      bash scripts/run_joint_training.sh "${args[@]}"
    fi
    ;;
  *) echo 'Usage: bfs_joint.sh setup|prepare|check|train' >&2; exit 2 ;;
esac
