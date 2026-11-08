#!/usr/bin/env bash
# AWS CLI variant based on the supplied script. Run from any working directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-${SCRIPT_DIR}/../.env}"

sync_options=(--no-overwrite --exclude '*')
dry_run=false
case "${1:-}" in
  --dry-run) dry_run=true; sync_options+=(--dryrun); shift ;;
  -h|--help)
    echo "Usage: bash scripts/download_dataset.sh [--dry-run]"
    echo "Reads repository .env (override with ENV_FILE). Requires AWS CLI with --no-overwrite."
    exit 0 ;;
esac
if (( $# )); then
  echo "Unknown argument. Use --help." >&2
  exit 2
fi

if [[ -f "$ENV_FILE" ]]; then
  # Read only your own .env: sourcing expands HOME and preserves quoted spaces.
  set -a
  source "$ENV_FILE"
  set +a
fi

: "${AWS_ACCESS_KEY_ID:?Set AWS_ACCESS_KEY_ID in .env}"
: "${AWS_SECRET_ACCESS_KEY:?Set AWS_SECRET_ACCESS_KEY in .env}"
: "${AWS_DEFAULT_REGION:?Set AWS_DEFAULT_REGION in .env}"
: "${S3_DATASET_PATH:?Set S3_DATASET_PATH in .env}"
: "${LOCAL_DOWNLOAD_PATH:?Set LOCAL_DOWNLOAD_PATH in .env}"
if ! command -v aws >/dev/null 2>&1; then
  echo "AWS CLI is missing. Install it, or use scripts/download_dataset.py." >&2
  exit 1
fi

# Limit the prefix sync to the 57 supplied filenames.
for ((part = 1; part <= 57; part++)); do
  printf -v name 'EJUST-GAIT-Thermal-1_part_%03d.zip' "$part"
  sync_options+=(--include "$name")
done
case "${AWS_REQUEST_PAYER:-}" in
  '') ;;
  requester) sync_options+=(--request-payer requester) ;;
  *) echo "AWS_REQUEST_PAYER must be empty or requester." >&2; exit 1 ;;
esac

echo "Source: $S3_DATASET_PATH"
echo "Destination: $LOCAL_DOWNLOAD_PATH"
if [[ "$dry_run" == false ]]; then
  mkdir -p "$LOCAL_DOWNLOAD_PATH"
fi
if aws s3 sync "$S3_DATASET_PATH" "$LOCAL_DOWNLOAD_PATH" \
    "${sync_options[@]}"; then
  echo "Done. Existing files were skipped (their ZIP integrity was not checked)."
else
  echo "Download failed. If --no-overwrite is unknown, update AWS CLI or use the Python downloader." >&2
  exit 1
fi
