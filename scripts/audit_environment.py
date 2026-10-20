import argparse
import shutil
import subprocess
from pathlib import Path

import _bootstrap  # noqa: F401
from thermal_gait.utils import atomic_json, environment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/environment_audit.json")
    p.add_argument("--storage", default=".")
    args = p.parse_args()
    result = environment()
    result["storage"] = {"path": str(Path(args.storage).resolve()), **shutil.disk_usage(args.storage)._asdict()}
    result["nvcc_available"] = shutil.which("nvcc") is not None
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        result["nvidia_smi"] = proc.stdout
    result["unverified_institutional_settings"] = [
        "workspace persistence", "idle/session timeouts", "GPU exclusivity",
        "quota", "permitted biometric data storage", "scheduler availability",
    ]
    atomic_json(args.out, result)
    print(f"CUDA={result['cuda_available']}; GPU={result.get('gpu', 'none')}; audit={args.out}")


if __name__ == "__main__":
    main()
