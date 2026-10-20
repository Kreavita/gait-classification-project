import argparse
import json

import _bootstrap  # noqa: F401
from thermal_gait.training.runner import run
from thermal_gait.utils import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="One training batch; no test evaluation or benchmark result")
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int)
    p.add_argument("--runs-root")
    args = p.parse_args()
    cfg = load_config(args.config)
    for key in ["device", "seed", "runs_root"]:
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.device == "cpu":
        cfg["training"]["precision"] = "fp32"
    path = run(cfg, args.resume, args.smoke)
    status = json.loads((path / "status.json").read_text())
    print(f"{path}: {status['status']}")
    return {"completed": 0, "ready": 0, "blocked": 2, "failed": 1}[status["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
