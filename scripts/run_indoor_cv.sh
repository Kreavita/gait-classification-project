#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${WORK_ROOT:?Set WORK_ROOT in .env}" "${DATA_ROOT:?Set DATA_ROOT in .env}"
export MANIFEST_ROOT="${MANIFEST_ROOT:-$WORK_ROOT/manifests_full_v2}"
export INDOOR_ROOT="${INDOOR_ROOT:-$WORK_ROOT/indoor_cv_v1}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORK_ROOT/.cache}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
exec .venv/bin/python scripts/indoor_cv.py "$@"
