#!/usr/bin/env bash
set -euo pipefail

# Keep this disposable experiment independent from production training/prediction.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$ROOT/../.." && pwd)"
if [[ $# -lt 3 || $# -gt 4 ]]; then
  cat <<'USAGE'
Usage: bash diagnostics/generic_nonpoly_reference/run.sh COHORT_TSV BAM SOURCE_NAME [--scan-bam]
Default: metadata-only preflight; does not read BAM records or fit models.
--scan-bam: one read-only BAM pass, then four CPU regression controls.
Environment: RUN_ID, WINDOW_CONFIG, ANALYSIS_PYTHON, BONITO_PYTHON, SEED.
All outputs, logs and caches remain below this diagnostic directory.
USAGE
  exit 2
fi
MODE="${4:-}"
if [[ -n "$MODE" && "$MODE" != --scan-bam ]]; then
  echo 'Unknown mode; expected --scan-bam.' >&2
  exit 2
fi
RUN_ID="${RUN_ID:-generic-nonpoly-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo 'RUN_ID must be a simple directory name.' >&2
  exit 2
fi
ANALYSIS_PYTHON="${ANALYSIS_PYTHON:-$REPO/.venv/bin/python}"
BONITO_PYTHON="${BONITO_PYTHON:-$REPO/src/bonito/.venv/bin/python}"
PYTHON="$ANALYSIS_PYTHON"
if [[ "$MODE" == --scan-bam ]]; then
  PYTHON="$BONITO_PYTHON"
fi
if [[ ! -x "$PYTHON" || ! -x "$ANALYSIS_PYTHON" ]]; then
  echo 'Required existing Python environment is missing; no dependencies installed.' >&2
  exit 2
fi
OUTPUT="$ROOT/outputs/$RUN_ID"
"$ANALYSIS_PYTHON" - "$ROOT" "$OUTPUT" <<'PY'
import sys
from pathlib import Path
root, output = (Path(value) for value in sys.argv[1:])
if not output.resolve().is_relative_to(root.resolve()) or output.exists():
    raise ValueError('output escapes diagnostics or already exists')
for name in ('logs', 'cache', 'cache/tmp', 'cache/matplotlib'):
    (output / name).mkdir(parents=True, exist_ok=False)
PY
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$OUTPUT/cache/tmp" MPLCONFIGDIR="$OUTPUT/cache/matplotlib"
export XDG_CACHE_HOME="$OUTPUT/cache"
ARGS=(--cohort "$1" --bam "$2" --source-name "$3"
      --output-dir "$OUTPUT/analysis"
      --window-config "${WINDOW_CONFIG:-$ROOT/window_config.json}")
if [[ "$MODE" == --scan-bam ]]; then
  ARGS+=(--scan-bam)
fi
echo "Diagnostic directory: $OUTPUT"
"$PYTHON" "$ROOT/prepare.py" "${ARGS[@]}" 2>&1 | tee "$OUTPUT/logs/prepare.log"
if [[ "$MODE" == --scan-bam ]]; then
  "$ANALYSIS_PYTHON" "$ROOT/fit.py" --audit-dir "$OUTPUT/analysis" \
    --seed "${SEED:-20260923}" 2>&1 | tee "$OUTPUT/logs/fit.log"
else
  echo 'Preflight complete. No BAM records read; scan and fits have not run.'
fi
