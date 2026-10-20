"""Recompute metrics from saved recording embeddings without retraining."""
import argparse
import json
from pathlib import Path

import numpy as np
import _bootstrap  # noqa: F401
from thermal_gait.evaluation.protocol import evaluate_embeddings
from thermal_gait.utils import atomic_json, load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--protocol", help="Optional new protocol; outputs reevaluation.json, preserves original metrics")
    args = p.parse_args()
    root = Path(args.run_dir)
    cfg = load_config(root / "run_config.yaml")
    protocol = load_config(args.protocol) if args.protocol else cfg["evaluation"]
    with np.load(root / "test_embeddings.npz", allow_pickle=False) as data:
        embeddings = data["embeddings"]
    rows = json.loads((root / "test_recordings.json").read_text())
    metrics = evaluate_embeddings(embeddings, rows, protocol, protocol.get("bootstrap_repetitions", 1000), cfg["seed"])
    atomic_json(root / "reevaluation.json", metrics)
    print(root / "reevaluation.json")


if __name__ == "__main__":
    main()
