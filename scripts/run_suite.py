"""Run experiments sequentially in child processes so CUDA memory is released."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from thermal_gait.utils import atomic_json, load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="configs/suite.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"])
    args = p.parse_args()
    if args.smoke_only and args.skip_smoke:
        p.error("--smoke-only and --skip-smoke are mutually exclusive")
    suite = load_config(args.suite)
    summary = []
    for config in suite["experiments"]:
        for seed in args.seeds:
            base = [sys.executable, "scripts/run_experiment.py", "--config", config, "--seed", str(seed)]
            if args.resume:
                base.append("--resume")
            if args.device:
                base += ["--device", args.device]
            code = 0
            if not args.skip_smoke:
                code = subprocess.run([*base, "--smoke"]).returncode
                if code:
                    summary.append({"config": config, "seed": seed, "phase": "smoke", "exit_code": code})
                    if code < 0 or code == 130:
                        break
                    continue
            if not args.smoke_only:
                code = subprocess.run(base).returncode
            summary.append({"config": config, "seed": seed, "phase": "smoke" if args.smoke_only else "full", "exit_code": code})
        if summary and (summary[-1]["exit_code"] < 0 or summary[-1]["exit_code"] == 130):
            break
    out = Path(suite["runs_root"]) / "suite_status.json"
    atomic_json(out, summary)
    print(json.dumps(summary, indent=2))
    if any(r["exit_code"] not in {0, 2} for r in summary):
        return 1
    return 2 if any(r["exit_code"] == 2 for r in summary) else 0


if __name__ == "__main__":
    raise SystemExit(main())
