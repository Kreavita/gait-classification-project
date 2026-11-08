#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${DATA_ROOT:?Set DATA_ROOT in .env}"
: "${WORK_ROOT:?Set a NEW WORK_ROOT in .env}"
export CACHE_ROOT="${CACHE_ROOT:-$WORK_ROOT/cache_full_v2}"
export MANIFEST_ROOT="${MANIFEST_ROOT:-$WORK_ROOT/manifests_full_v2}"
export RUNS_ROOT="${RUNS_ROOT:-$WORK_ROOT/runs_full_v2}"
export DATA_CONFIG=configs/data_full.yaml
export EXPECTED_ARCHIVES=57
export REQUIRE_RECORDING_METADATA=1
if [[ "${1:-}" == --audit-only ]]; then
  if (( $# != 1 )); then echo '--audit-only takes no other arguments' >&2; exit 2; fi
  python scripts/audit_dataset.py --data-root "$DATA_ROOT" \
    --manifest-dir "$WORK_ROOT/audit_unreviewed_v2" --full-hash --verify-images \
    --expected-archives 57 --require-metadata --out "$WORK_ROOT/full_dataset_audit.md"
  echo "Review audit_unreviewed_v2/audit.json and recording_mapping.template.json before training."
  exit 0
fi
: "${RECORDING_METADATA:?Run --audit-only, review the mapping, then set RECORDING_METADATA to the reviewed JSON}"
bash scripts/run_chain.sh "$@"
