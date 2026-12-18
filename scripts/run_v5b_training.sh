#!/usr/bin/env bash
# Separate V5-B comparison. No training unless --run is supplied.
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
if [[ -n "${GPU_ID:-}" ]]; then
  [[ "$GPU_ID" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Select one physical GPU_ID' >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
umask 077
exec "$project/src/bonito/.venv/bin/python" -u -m holypoly.training.v5b_command "$@"
