"""Run matched mixed-environment and outdoor-only four-fold classification."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

sys.path.insert(0, str(Path.cwd() / "scripts"))
import indoor_cv as indoor
from outdoor_training import augmented_rows
from thermal_gait.data.prepare import representation_starts
from thermal_gait.data.splits import coverage, validate_splits
from thermal_gait.training.conditions import TARGETS, classification_metrics
from thermal_gait.utils import atomic_json, file_hash, load_config


ARMS = ("mixed", "outdoor_only")


def read(path):
    return json.loads(path.read_text())


def save_manifest(path, manifest):
    if path.exists():
        if read(path) != manifest:
            raise ValueError(f"Existing manifest differs: {path}")
    else:
        atomic_json(path, manifest)


def validate_model_cohort(rows, cfg):
    data = cfg["data"]
    subset = [r for r in rows if r["condition"] in data["include_conditions"]]
    if data["representation"] in {"silhouette", "context"}:
        subset = [r for r in subset if len(representation_starts(
            r, data["representation"], data["clip_length"], data.get("stride", 1)))]
    validate_splits(subset)
    for split in ("train", "val", "test"):
        observed = {r["condition"] for r in subset if r["split"] == split}
        if observed != set(data["include_conditions"]):
            raise ValueError(f'{cfg["id"]} lacks class coverage in {split}')
    return {r["sequence_id"]: r for r in subset if r["split"] == "test"}


def score(held_out, predictions, task):
    ids = [p["sequence_id"] for p in predictions]
    if len(ids) != len(set(ids)) or set(ids) != set(held_out):
        raise ValueError("Predictions differ from the expected held-out cohort")
    return classification_metrics([p["probabilities"] for p in predictions], [held_out[i] for i in ids], task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True, type=Path)
    parser.add_argument("--mixed-cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=("plan", "smoke", "full"), default="plan")
    parser.add_argument("--models", nargs="+", help="Condition configuration IDs and optional speed. Defaults to all.")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 5), default=list(range(1, 5)))
    parser.add_argument("--speed-geometry", type=Path, help="Mixed geometry measurements from the completed outdoor-training study")
    args = parser.parse_args()
    study, cache, out = (p.resolve() for p in (args.study_root, args.mixed_cache, args.out))
    if any(out == p or out in p.parents or p in out.parents for p in (study, cache)):
        parser.error("Use a separate output root")
    if len(args.folds) != len(set(args.folds)):
        parser.error("Select each fold once")
    os.environ.setdefault("RUNS_ROOT", str(out))
    os.environ.setdefault("CACHE_ROOT", str(cache))
    configs = {p.stem: p for p in sorted(Path("configs/conditions").glob("C*.yaml"))}
    models = set(args.models or [*configs, "speed"])
    if not configs or models - {*configs, "speed"}:
        parser.error("Run from the experiment checkout and use known model IDs")
    mixed_path = cache/"split_manifest.json"
    mixed = read(mixed_path)
    if read(cache/"preprocessing.json")["config"]["mode"] != "background_v4":
        raise ValueError("Expected the mixed temporal-mask cache")
    outside = [r for r in mixed["recordings"] if r["environment"] == "outdoor"]
    original = read(study/"background_v4/fold_1/manifest.json")["recordings"]
    if {r["person_id"] for r in outside} & {r["person_id"] for r in original}:
        raise ValueError("Indoor and outdoor participant labels overlap; reuse a joint split assignment")
    groups = indoor.fold_groups(outside)
    cohort = []
    plans = {}
    for fold in args.folds:
        base_path = study/"background_v4"/f"fold_{fold}"/"manifest.json"
        base = read(base_path)["recordings"]
        augmented = augmented_rows(base, mixed["recordings"])
        for arm in ARMS:
            data = []
            for row in augmented:
                if row["environment"] == "outdoor":
                    group = groups[row["person_id"]]
                    split = "test" if group == fold-1 else "val" if group == fold%4 else "train"
                    data.append(dict(row, split=split))
                elif arm == "mixed":
                    data.append(row)
            validate_splits(data)
            folder = out/arm/f"fold_{fold}"
            manifest_path = folder/"manifest.json"
            manifest = dict(mixed, recordings=data, coverage=coverage(data), outer_fold=fold,
                            protocol=arm+"_participant_cv", indoor_manifest_sha256=file_hash(base_path),
                            mixed_cache_manifest_sha256=file_hash(mixed_path))
            plans[manifest_path] = manifest
            for task in indoor.TASKS:
                conditions = list(TARGETS[task])
                counts = Counter(f'{r["environment"]}.{r["split"]}' for r in data if r["condition"] in conditions)
                print(arm, fold, task, dict(sorted(counts.items())), flush=True)
                for model in sorted(models & configs.keys()):
                    cfg = load_config(configs[model])
                    cfg.update(task=task, runs_root=str(folder/task))
                    cfg["data"].update(cache_root=str(cache), manifest=str(manifest_path), include_conditions=conditions)
                    test = validate_model_cohort(data, cfg)
                    cohort.append((arm, fold, task, model, cfg, test))
    print(f'{len(cohort)} model jobs, {len(plans)*2 if "speed" in models else 0} measured-speed baselines', flush=True)
    if args.stage == "plan":
        return 0
    if "speed" in models and args.stage == "full" and not args.speed_geometry:
        parser.error("Pass --speed-geometry for the measured-speed baseline")
    for path, data in plans.items():
        save_manifest(path, data)
    failures, pooled = {}, defaultdict(dict)
    for arm, fold, task, model, cfg, test in cohort:
        folder = Path(cfg["runs_root"])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f'{model}.yaml'
        config_text = yaml.safe_dump(cfg)
        if not path.exists():
            path.write_text(config_text)
        if path.read_text() != config_text:
            raise ValueError(f"Existing configuration differs: {path}")
        cmd = [sys.executable, "scripts/run_experiment.py", "--config", str(path), "--resume"]
        for phase in (("smoke",) if args.stage == "smoke" else ("smoke", "full")):
            status = subprocess.run(cmd + (["--smoke"] if phase == "smoke" else [])).returncode
            if status:
                failures[f"{arm}/{fold}/{task}/{model}"] = {"phase": phase, "exit_code": status}
                atomic_json(out/"failures.json", failures)
                break
        else:
            if args.stage == "full":
                path = folder/f'{model}_seed{cfg["seed"]}'/"full/test_predictions.json"
                predictions = read(path)
                score(test, predictions, task)
                pooled[arm, task, model][fold] = (test, predictions)
    if args.stage == "full" and "speed" in models:
        saved = read(args.speed_geometry)
        if saved["provenance"]["cache_manifest_sha256"] != file_hash(mixed_path):
            raise ValueError("Speed measurements were computed on a different cache manifest")
        for path, manifest in plans.items():
            arm = path.parents[1].name
            fold = manifest["outer_fold"]
            for task in indoor.TASKS:
                predictions = indoor.speed_predictions(manifest["recordings"], task, saved["measurements"])
                ids = {p["sequence_id"] for p in predictions}
                test = {r["sequence_id"]: r for r in manifest["recordings"] if r["split"] == "test" and r["sequence_id"] in ids}
                atomic_json(path.parent/task/"speed.json", predictions)
                pooled[arm, task, "speed"][fold] = (test, predictions)
    if args.stage == "full":
        results = {}
        for (arm, task, model), folds in pooled.items():
            if set(folds) != set(args.folds):
                continue
            test, predictions = {}, []
            for rows, entries in folds.values():
                if test.keys() & rows.keys():
                    raise ValueError("Repeated outer-test recordings")
                test.update(rows)
                predictions.extend(entries)
            other = pooled.get((ARMS[1] if arm == ARMS[0] else ARMS[0], task, model), {})
            if set(other) == set(folds):
                outside_test = {i for i, row in test.items() if row["environment"] == "outdoor"}
                other_outside = {i for rows, _ in other.values() for i, row in rows.items() if row["environment"] == "outdoor"}
                if outside_test != other_outside:
                    raise ValueError("Mixed and outdoor-only test cohorts differ")
            results[f"{arm}/{task}/{model}"] = score(test, predictions, task)
        atomic_json(out/"pooled_metrics.json", results)
    atomic_json(out/"failures.json", failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
