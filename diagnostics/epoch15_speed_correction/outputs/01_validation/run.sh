#!/usr/bin/env bash
set -euo pipefail
# From repo root. Usage: bash run.sh infer|analyze|plot <source-run> <output-dir>
stage=$1
source_id=$2
dest=$3
gpu=${CUDA_VISIBLE_DEVICES:?Set one physical GPU}
repo=$(pwd -P)
export PYTHONPATH="$repo/src:$repo/src/bonito"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$dest/cache" TORCH_HOME="$dest/cache/torch" MPLCONFIGDIR="$dest/cache/mpl"
export TRITON_CACHE_DIR="$dest/cache/triton" TORCHINDUCTOR_CACHE_DIR="$dest/cache/inductor"
export NUMBA_CACHE_DIR="$dest/cache/numba" CUDA_CACHE_PATH="$dest/cache/cuda" TMPDIR="$dest/cache/tmp"
export MPLBACKEND=Agg
mkdir -p "$TMPDIR"
case "$stage" in
 infer|analyze) python_bin="$repo/src/bonito/.venv/bin/python";;
 plot) python_bin="$repo/.venv/bin/python";;
 *) exit 2;;
esac
"$python_bin" -Bu "$dest/$stage.py" "$source_id" "$dest" 2>&1 | tee "$dest/$stage.log"

