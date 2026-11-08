"""Run the classical E17 measurement and retrieval comparison on Coder (CPU)."""
import argparse
import os
from pathlib import Path

import _bootstrap  # noqa: F401
from thermal_gait.evaluation.speed_runner import run_speed
from thermal_gait.utils import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path(os.environ.get("WORK_ROOT", Path.home() / "gait-work"))
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", Path.home() / "gait-zips")))
    parser.add_argument("--inventory", type=Path, default=Path(os.environ.get("MANIFEST_ROOT", work / "manifests")) / "inventory.json")
    parser.add_argument("--cache-root", type=Path, default=Path(os.environ.get("CACHE_ROOT", work / "cache_v1")))
    parser.add_argument("--out", type=Path, default=work / "classical_speed_v1")
    parser.add_argument("--config", type=Path, default=Path("configs/classical_speed.yaml"))
    parser.add_argument("--evaluation", type=Path, default=Path("configs/evaluation.yaml"))
    parser.add_argument("--reference-runs", type=Path, help="Optional existing runs_ce_v2 directory for the comparison table")
    args = parser.parse_args()
    try:
        out = run_speed(args.data_root, args.inventory, args.cache_root, args.out,
                        load_config(args.config), load_config(args.evaluation), args.reference_runs)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"E17 measurement failed: {exc}\n")
    print(out / "report.md")


if __name__ == "__main__":
    main()
