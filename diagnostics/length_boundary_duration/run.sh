#!/usr/bin/env bash
# All temporary artifacts stay beside these diagnostic scripts; no model changes.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "Usage: bash diagnostics/length_boundary_duration/run.sh <length-manifest> <sequence-manifest> <predictions.tsv>"
  echo "Requires HOLYPOLY_WORK_ROOT and HOLYPOLY_DATA_ROOT; paths relative to work root."
  exit 2
fi
: "${HOLYPOLY_WORK_ROOT:?Set external work root}"
: "${HOLYPOLY_DATA_ROOT:?Set read-only raw data root}"
DIAGNOSTIC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$DIAGNOSTIC_ROOT/../.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONDONTWRITEBYTECODE=1
OUTPUT="$DIAGNOSTIC_ROOT/outputs/check-$(date +%Y%m%d-%H%M%S)-$$"
"$PROJECT_ROOT/.venv/bin/python" "$DIAGNOSTIC_ROOT/inspect_metadata.py" \
  --data-root "$HOLYPOLY_DATA_ROOT" --work-root "$HOLYPOLY_WORK_ROOT" \
  --manifest "$1" --sequence-manifest "$2" --predictions "$3" --output-dir "$OUTPUT"
"$PROJECT_ROOT/src/bonito/.venv/bin/python" "$DIAGNOSTIC_ROOT/probe_signals.py" \
  --data-root "$HOLYPOLY_DATA_ROOT" --output-dir "$OUTPUT"
"$PROJECT_ROOT/.venv/bin/python" "$DIAGNOSTIC_ROOT/check_cohorts.py" --output-dir "$OUTPUT"
"$PROJECT_ROOT/.venv/bin/python" "$DIAGNOSTIC_ROOT/plot_report.py" --output-dir "$OUTPUT"
echo "Finished: $OUTPUT/REPORT.md"
