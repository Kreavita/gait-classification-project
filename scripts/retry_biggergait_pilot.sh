#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi

pilot_root="${1:-$HOME/gait-work-classification-v1/runs_background_v4_pilot1}"
retry_root="${pilot_root%/}_biggergait_retry1"
config="$pilot_root/C08_biggergait_seed42/full/run_config.yaml"
python=.venv/bin/python
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$(dirname "$pilot_root")/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"

# The archived resolved config points to the original prepared cache on Coder.
# Check its manifest before creating a run, even if .env now selects indoor CV.
"$python" - "$config" <<'PY'
import hashlib
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
manifest = Path(cfg["data"]["manifest"])
if hashlib.sha256(manifest.read_bytes()).hexdigest() != "f4f9ace598ce157a7d176a2e52fde9e9ba9fd70cec651cda0ddf3500ff9ea499":
    raise SystemExit(f"Manifest differs from the archived mixed pilot: {manifest}")
PY

args=(--config "$config" --runs-root "$retry_root" --resume)
"$python" scripts/run_experiment.py "${args[@]}" --smoke
"$python" scripts/run_experiment.py "${args[@]}"

full="$retry_root/C08_biggergait_seed42/full"
"$python" - "$full" <<'PY'
import json
import sys
from pathlib import Path

full = Path(sys.argv[1])
status = json.loads((full / "status.json").read_text())
if status.get("test_recording_set_sha256") != "fc819d2a7dc8ae67993c37c7f2037370637d87663c3935482a36b8b22dfc595d":
    raise SystemExit("Test recordings differ from the other mixed-pilot classifiers")
scores = json.loads((full / "metrics.json").read_text())["overall"]
print(f"{full}\nAccuracy {scores['accuracy']:.1%}, balanced accuracy {scores['balanced_accuracy']:.1%}, "
      f"macro-F1 {scores['macro_f1']:.1%}, elapsed {status['wall_seconds']:.1f} s")
PY
