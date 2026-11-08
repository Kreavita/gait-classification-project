"""Check prepared data and report coverage without constructing a model."""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from thermal_gait.data.prepare import valid_starts
from thermal_gait.evaluation.protocol import protocol_pairs
from thermal_gait.training.runner import read_data
from thermal_gait.utils import atomic_json, load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--cache-root")
    p.add_argument("--out")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.cache_root:
        cfg["data"]["cache_root"] = args.cache_root
        cfg["data"]["manifest"] = str(Path(args.cache_root) / "split_manifest.json")
    subsets, digest = read_data(cfg)
    result = {"manifest_sha256": digest, "splits": {}, "recordings_without_contiguous_clip": {}}
    for split, rows in subsets.items():
        pairs = {}
        for name, gallery, queries, allowed in protocol_pairs(rows, cfg["evaluation"]):
            pairs[name] = sum(bool(allowed[i, j]) and rows[q]["person_id"] == rows[g]["person_id"]
                              for i, q in enumerate(queries) for j, g in enumerate(gallery))
        result["splits"][split] = {
            "identities": len({r["person_id"] for r in rows}), "recordings": len(rows),
            "identities_by_environment": {env: len({r["person_id"] for r in rows if r["environment"] == env})
                                          for env in ("indoor", "outdoor")},
            "genuine_pairs": pairs,
        }
    for length in [16, 32, 48]:
        result["recordings_without_contiguous_clip"][str(length)] = sum(
            not len(valid_starts(r["frame_indices"], length)) for rows in subsets.values() for r in rows
        )
    if args.out:
        atomic_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
