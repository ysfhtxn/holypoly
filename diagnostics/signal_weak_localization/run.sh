#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$ROOT/../.." && pwd)"
cd "$PROJECT"
: "${MANIFEST:?Set MANIFEST to the original length manifest}"
: "${MODEL_DIR:?Set MODEL_DIR to the original pretrained Bonito v5 model}"
: "${DATA_ROOT:?Set DATA_ROOT to the read-only raw data root}"
PREFIX=preflight
if [[ ${1:-} == "--execute" ]]; then PREFIX=signal-weak-localization; fi
RUN_ID="${RUN_ID:-$PREFIX-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "RUN_ID must contain only letters, digits, _ or -" >&2
  exit 2
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--execute" ) ]]; then
  echo "Usage: bash diagnostics/signal_weak_localization/run.sh [--execute]" >&2
  exit 2
fi
mkdir -p "$ROOT/outputs/cache/tmp" "$ROOT/outputs/logs"
if [[ -e "$ROOT/outputs/$RUN_ID" || -e "$ROOT/outputs/logs/$RUN_ID.log" ]]; then
  echo "Run directory or log exists; choose a new RUN_ID" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT/src/bonito:$PROJECT/src"
export XDG_CACHE_HOME="$ROOT/outputs/cache"
export TMPDIR="$ROOT/outputs/cache/tmp"
export TORCH_HOME="$ROOT/outputs/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/outputs/cache/inductor"
export TRITON_CACHE_DIR="$ROOT/outputs/cache/triton"
export TORCH_EXTENSIONS_DIR="$ROOT/outputs/cache/extensions"
export CUDA_CACHE_PATH="$ROOT/outputs/cache/cuda"
export MPLCONFIGDIR="$ROOT/outputs/cache/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ $# -eq 1 ]]; then
  : "${GPU_ID:?Explicitly select GPU_ID for real execution}"
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
read -r -a seeds <<< "${SEEDS:-20260923 20260924 20260925}"
set -o noclobber
exec > >(tee "$ROOT/outputs/logs/$RUN_ID.log") 2>&1
"$PROJECT/src/bonito/.venv/bin/python" "$ROOT/run.py" \
  --manifest "$MANIFEST" --model-dir "$MODEL_DIR" --data-root "$DATA_ROOT" \
  --output-dir "$ROOT/outputs/$RUN_ID" \
  --train-per-group "${TRAIN_PER_GROUP:-20}" \
  --validation-per-group "${VALIDATION_PER_GROUP:-10}" \
  --epochs "${EPOCHS:-100}" --seeds "${seeds[@]}" "$@"
if [[ $# -eq 1 ]]; then
  "$PROJECT/.venv/bin/python" "$ROOT/analyze.py" "$ROOT/outputs/$RUN_ID"
  "$PROJECT/src/bonito/.venv/bin/python" "$ROOT/inspect_capacity.py" \
    "$ROOT/outputs/$RUN_ID"
fi
