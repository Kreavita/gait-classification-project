#!/usr/bin/env bash
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the directory containing all dataset ZIP parts}"
: "${WORK_ROOT:?Set WORK_ROOT to persistent Coder storage}"
export CACHE_ROOT="${CACHE_ROOT:-$WORK_ROOT/cache_v1}"
export MANIFEST_ROOT="${MANIFEST_ROOT:-$WORK_ROOT/manifests}"
export RUNS_ROOT="${RUNS_ROOT:-$WORK_ROOT/runs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORK_ROOT/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
mkdir -p "$WORK_ROOT" "$MANIFEST_ROOT" "$RUNS_ROOT"
python scripts/audit_environment.py --storage "$WORK_ROOT" --out "$RUNS_ROOT/environment_audit.json"
python scripts/audit_dataset.py --data-root "$DATA_ROOT" --manifest-dir "$MANIFEST_ROOT" \
  --full-hash --verify-images --out "$WORK_ROOT/dataset_audit.md"
python scripts/prepare_data.py --config configs/data.yaml
python scripts/validate_data.py --out "$WORK_ROOT/data_validation.json"
suite_exit=0
python scripts/run_suite.py "$@" || suite_exit=$?
python scripts/aggregate_results.py --runs-root "$RUNS_ROOT" --out "$WORK_ROOT/results_report.md"
exit "$suite_exit"
