#!/usr/bin/env bash
# Reuse the C2 branch driver and lock the intervention to D3.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../v5b_d1/run.sh" "$@" --ablation D3
