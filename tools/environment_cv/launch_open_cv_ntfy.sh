#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."
study_work="${GAIT_STUDY_ROOT:-$HOME/gait-work-classification-v1}"
out="${OPEN_CV_ROOT:-$study_work/indoor_cv_open_v1}"

if [[ "${1:-}" == --run ]]; then
    if [[ -f .env ]]; then
        set -a
        source .env
        set +a
    fi
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$study_work/.cache}"
    export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
    export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
    exec .venv/bin/python -u scripts/run_open_experiments.py \
        --stage full \
        --study-root "$study_work/indoor_cv_v1" \
        --mixed-cache "${MIXED_CACHE_ROOT:-$study_work/cache_background_v4_pilot1}" \
        --inventory "${MANIFEST_ROOT:-$study_work/manifests_full_v2}/inventory.json" \
        --out "$out"
fi

mkdir -p "$out"
exec 9>"$out/.launch.lock"
flock -n 9 || { echo "The batch is already running in this launcher." >&2; exit 1; }
trap 'rc=$?; printf "%s\n" "$rc" > "$out/batch_exit_code"; exit "$rc"' EXIT
.venv/bin/python -u "$script_dir/notify_batch.py" "$out" bash "$script_dir/launch_open_cv_ntfy.sh" --run 2>&1 |
    tee -a "$out/batch.log"
