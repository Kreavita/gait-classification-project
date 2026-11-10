#!/usr/bin/env bash
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the ZIP fallback directory or extracted dataset root}"
: "${WORK_ROOT:?Set WORK_ROOT to persistent Coder storage}"
export CACHE_ROOT="${CACHE_ROOT:-$WORK_ROOT/cache_background_v4}"
export MANIFEST_ROOT="${MANIFEST_ROOT:-$WORK_ROOT/manifests}"
export RUNS_ROOT="${RUNS_ROOT:-$WORK_ROOT/runs_background_v4}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORK_ROOT/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
mkdir -p "$WORK_ROOT" "$MANIFEST_ROOT" "$RUNS_ROOT"
if [[ ! -e "$RUNS_ROOT/environment_audit.json" ]]; then
  python scripts/audit_environment.py --storage "$WORK_ROOT" --out "$RUNS_ROOT/environment_audit.json"
fi
audit_args=(--strict)
if [[ -n "${LABEL_POLICY_CONFIG:-}" ]]; then audit_args+=(--label-policy "$LABEL_POLICY_CONFIG"); fi
if [[ -n "${RECORDING_METADATA:-}" ]]; then audit_args+=(--metadata "$RECORDING_METADATA"); fi
if [[ "${REQUIRE_RECORDING_METADATA:-0}" == 1 ]]; then audit_args+=(--require-metadata); fi
if [[ -n "${EXPECTED_ARCHIVES:-}" ]]; then audit_args+=(--expected-archives "$EXPECTED_ARCHIVES"); fi
python scripts/audit_dataset.py --data-root "$DATA_ROOT" --manifest-dir "$MANIFEST_ROOT" \
  --full-hash --verify-images "${audit_args[@]}" --out "$WORK_ROOT/dataset_audit.md"
python scripts/prepare_data.py --config "${DATA_CONFIG:-configs/data_conditions.yaml}"
python scripts/validate_data.py --config "${VALIDATION_CONFIG:-configs/conditions/C12_resnet_xlstm.yaml}" --out "$WORK_ROOT/data_validation.json"
suite_exit=0
python scripts/run_suite.py "$@" || suite_exit=$?
python scripts/aggregate_results.py --runs-root "$RUNS_ROOT" --out "$WORK_ROOT/results_report.md"
exit "$suite_exit"
