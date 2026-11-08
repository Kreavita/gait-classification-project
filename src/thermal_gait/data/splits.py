from __future__ import annotations

import random
from collections import defaultdict


def make_splits(rows, seed=42, fractions=(0.7, 0.15, 0.15), stratify_environment=False):
    if stratify_environment:
        environments = defaultdict(set)
        for row in rows:
            environments[row["person_id"]].add(row["environment"])
        strata = defaultdict(list)
        for row in rows:
            strata[tuple(sorted(environments[row["person_id"]]))].append(row)
        assignments = {}
        for stratum, subset in sorted(strata.items()):
            if len({r["person_id"] for r in subset}) < 6:
                raise ValueError(f"Too few identities for environment stratum {stratum}; define a reviewed protocol")
            assignments.update({r["person_id"]: r["split"] for r in make_splits(subset, seed, fractions)})
        assigned = [{**r, "split": assignments[r["person_id"]]} for r in rows]
        validate_splits(assigned)
        return assigned
    if len(fractions) != 3 or abs(sum(fractions) - 1) > 1e-6 or min(fractions) <= 0:
        raise ValueError("Need three positive split fractions summing to one")
    identities = sorted({r["person_id"] for r in rows})
    if len(identities) < 6:
        raise ValueError("At least six identities required for train/validation/test with negatives")
    random.Random(seed).shuffle(identities)
    n_val = max(2, round(len(identities) * fractions[1]))
    n_test = max(2, round(len(identities) * fractions[2]))
    n_train = len(identities) - n_val - n_test
    if n_train < 2:
        raise ValueError("Too few training identities")
    result = {}
    for split, ids in [
        ("train", identities[:n_train]),
        ("val", identities[n_train:n_train + n_val]),
        ("test", identities[n_train + n_val:]),
    ]:
        result.update({identity: split for identity in ids})
    assigned = [{**r, "split": result[r["person_id"]]} for r in rows]
    validate_splits(assigned)
    return assigned


def validate_splits(rows):
    owners, recordings, fingerprints, frames = {}, {}, {}, {}
    keys = set()
    for r in rows:
        if r["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid split")
        key = r["sequence_id"]
        if key in keys:
            raise ValueError("Duplicate sequence")
        keys.add(key)
        if r["condition"] not in {"normal", "fast", "bag"} or r["environment"] not in {"indoor", "outdoor"}:
            raise ValueError("Invalid condition/environment")
        for table, ident, value, error in [
            (owners, r["person_id"], r["split"], "Identity leakage"),
            (recordings, r["source_recording_id"], (r["person_id"], r["split"]), "Recording leakage"),
            (fingerprints, r.get("content_fingerprint"), (r["person_id"], r["split"]), "Duplicate content leakage"),
        ]:
            if ident:
                if ident in table and table[ident] != value:
                    raise ValueError(error)
                table[ident] = value
        for fingerprint in r.get("frame_fingerprints", []):
            if fingerprint in frames and frames[fingerprint] != r["split"]:
                raise ValueError("Duplicate frame leakage across splits")
            frames[fingerprint] = r["split"]
    for split in ("train", "val", "test"):
        if len({r["person_id"] for r in rows if r["split"] == split}) < 2:
            raise ValueError(f"Need at least two identities in {split}")


def coverage(rows):
    result = defaultdict(lambda: defaultdict(int))
    for r in rows:
        result[r["split"]][r["condition"]] += 1
    return {k: dict(v) for k, v in result.items()}
