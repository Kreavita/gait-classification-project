#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${DATA_ROOT:?Set DATA_ROOT in .env}"
: "${WORK_ROOT:?Set a NEW WORK_ROOT in .env}"
export CACHE_ROOT="${CACHE_ROOT:-$WORK_ROOT/cache_background_v4}"
export MANIFEST_ROOT="${MANIFEST_ROOT:-$WORK_ROOT/manifests_full_v2}"
export RUNS_ROOT="${RUNS_ROOT:-$WORK_ROOT/runs_background_v4}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORK_ROOT/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
task=conditions
if [[ "${1:-}" == --task ]]; then
  task="${2:?Use conditions, bag, reid or all}"; shift 2
fi
case "$task" in
  conditions) export DATA_CONFIG=configs/data_conditions.yaml; export VALIDATION_CONFIG=configs/conditions/C12_resnet_xlstm.yaml ;;
  bag) export DATA_CONFIG=configs/data_conditions.yaml; export VALIDATION_CONFIG=configs/bag/B12_resnet_xlstm.yaml ;;
  reid) export DATA_CONFIG=configs/data_full.yaml; export VALIDATION_CONFIG=configs/base.yaml ;;
  all) export DATA_CONFIG=configs/data_conditions.yaml; export VALIDATION_CONFIG=configs/conditions/C12_resnet_xlstm.yaml ;;
  *) echo 'Unknown task; use conditions, bag, reid or all' >&2; exit 2 ;;
esac
# Validate 57 source parts via extraction catalogs or fallback ZIPs.
export EXPECTED_ARCHIVES=57
export LABEL_POLICY_CONFIG="${LABEL_POLICY_CONFIG:-configs/dataset_labels_v1.json}"
export REQUIRE_RECORDING_METADATA="${REQUIRE_RECORDING_METADATA:-0}"
if [[ "${1:-}" == --audit-only ]]; then
  if (( $# != 1 )); then echo '--audit-only takes no other arguments' >&2; exit 2; fi
  audit_args=(--label-policy "$LABEL_POLICY_CONFIG")
  if [[ -n "${RECORDING_METADATA:-}" ]]; then audit_args+=(--metadata "$RECORDING_METADATA"); fi
  if [[ "$REQUIRE_RECORDING_METADATA" == 1 ]]; then audit_args+=(--require-metadata); fi
  python scripts/audit_dataset.py --data-root "$DATA_ROOT" \
    --manifest-dir "$WORK_ROOT/audit_labels_v1" --full-hash --verify-images \
    --expected-archives 57 "${audit_args[@]}" --out "$WORK_ROOT/full_dataset_audit.md"
  echo "Audit and explicit label-policy provenance: $WORK_ROOT/audit_labels_v1/audit.json"
  exit 0
fi
if [[ "$REQUIRE_RECORDING_METADATA" == 1 ]]; then
  : "${RECORDING_METADATA:?Strict identity review requested; set RECORDING_METADATA}"
fi
if [[ "$task" == all ]]; then
  # One audit; C/B share preparation, E retains its own complete-condition cohort.
  classification_cache="$CACHE_ROOT"
  reid_cache="${REID_CACHE_ROOT:-${CACHE_ROOT}_reid}"
  if [[ "$classification_cache" == "$reid_cache" ]]; then
    echo 'REID_CACHE_ROOT must differ from CACHE_ROOT' >&2; exit 2
  fi
  smoke_only=0
  suite_args=()
  for arg in "$@"; do
    case "$arg" in
      --smoke-only) smoke_only=1 ;;
      --skip-smoke|--suite|--suite=*) echo '--task all requires its own suites and smoke gate' >&2; exit 2 ;;
      *) suite_args+=("$arg") ;;
    esac
  done
  run_and_report() {
    local rc=0
    python scripts/run_suite.py "$@" || rc=$?
    python scripts/aggregate_results.py --runs-root "$RUNS_ROOT" --out "$WORK_ROOT/results_report.md"
    return "$rc"
  }
  echo 'Stage 1/2: smoke-test every suite before any full training'
  bash scripts/run_chain.sh --suite configs/suite_conditions.yaml --smoke-only ${suite_args[@]+"${suite_args[@]}"}
  python scripts/validate_data.py --config configs/bag/B12_resnet_xlstm.yaml --out "$WORK_ROOT/data_validation_bag.json"
  run_and_report --suite configs/suite_bag.yaml --smoke-only ${suite_args[@]+"${suite_args[@]}"}
  export CACHE_ROOT="$reid_cache"
  python scripts/prepare_data.py --config configs/data_full.yaml
  python scripts/validate_data.py --config configs/base.yaml --out "$WORK_ROOT/data_validation_reid.json"
  run_and_report --suite configs/suite_reid.yaml --smoke-only ${suite_args[@]+"${suite_args[@]}"}
  if (( smoke_only )); then exit 0; fi
  echo 'Stage 2/2: all smoke tests passed; starting sequential training'
  export CACHE_ROOT="$classification_cache"
  run_and_report --suite configs/suite_conditions.yaml --skip-smoke ${suite_args[@]+"${suite_args[@]}"}
  run_and_report --suite configs/suite_bag.yaml --skip-smoke ${suite_args[@]+"${suite_args[@]}"}
  export CACHE_ROOT="$reid_cache"
  run_and_report --suite configs/suite_reid.yaml --skip-smoke ${suite_args[@]+"${suite_args[@]}"}
  exit 0
fi
bash scripts/run_chain.sh --suite "configs/suite_${task}.yaml" "$@"
