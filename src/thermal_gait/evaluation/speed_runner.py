"""Reproducible, CPU-only E17 measurements from audited original frames."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import yaml

from thermal_gait.data.audit import FrameReader
from thermal_gait.data.storage import source_exists
from thermal_gait.data.splits import validate_splits
from thermal_gait.data.prepare import preprocessing_version, BACKGROUND_VERSION
from thermal_gait.data.temporal import TemporalSequence
from thermal_gait.data.prepare import representation_starts
from thermal_gait.evaluation.speed import FEATURES, evaluate_speed, foreground_geometry, measure_clip, selected_windows
from thermal_gait.utils import atomic_json, file_hash, object_hash


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def matching_reference_results(root, rows, protocol):
    """Only compare completed DL/control runs with exactly this held-out cohort."""
    if root is None:
        return [], []
    if not Path(root).is_dir():
        raise FileNotFoundError(f"Reference runs directory not found: {root}")
    wanted = {r["sequence_id"]: r for r in rows if r["split"] == "test"}
    groups, skipped = {}, []
    for path in sorted(Path(root).glob("*/full/status.json")):
        folder, status = path.parent, read_json(path)
        if status["status"] != "completed":
            continue
        try:
            test_rows = read_json(folder / "test_recordings.json")
            cfg = yaml.safe_load((folder / "run_config.yaml").read_text())
            if {r["sequence_id"] for r in test_rows} != set(wanted):
                raise ValueError("different test cohort")
            for row in test_rows:
                for key in ("person_id", "source_recording_id", "split", "frame_indices", "frame_fingerprints", "condition", "environment", "content_fingerprint"):
                    if row[key] != wanted[row["sequence_id"]][key]:
                        raise ValueError(f"different {key}")
                if not np.array_equal(representation_starts(row, cfg['data']['representation'], 16),
                                      representation_starts(row, 'thermal', 16)):
                    raise ValueError('different mask-filtered evaluation windows')
            if cfg["evaluation"]["comparisons"] != protocol["comparisons"]:
                raise ValueError("different evaluation protocol")
            if cfg["data"]["clip_length"] != 16 or cfg["data"].get("stride", 1) != 1:
                raise ValueError("different clip length/stride")
            if cfg["data"].get("eval_clips", 4) not in (1, 4):
                raise ValueError("different evaluation clip count")
            metrics = read_json(folder / "metrics.json")
            source = read_json(folder / "source_snapshot.json")
            settings = {k: v for k, v in cfg.items() if k not in {"id", "seed", "runs_root"}}
            group = object_hash({"settings": settings, "source": source["sha256"],
                                 "checkpoint": read_json(folder / "checkpoint_info.json")})[:16]
            for task, result in metrics["comparisons"].items():
                if result["status"] == "ok":
                    key = cfg["id"], group, task
                    groups.setdefault(key, []).append((cfg["seed"], result, cfg["data"].get("eval_clips", 4)))
        except (OSError, KeyError, ValueError) as exc:
            skipped.append({"run": str(folder), "reason": str(exc)})
    records = []
    for (experiment, group, task), values in groups.items():
        seeds = [v[0] for v in values]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate reference seed: {experiment}")
        record = {"experiment": experiment, "group": group, "family": "existing learned model or control",
                  "comparison": task, "status": "ok", "repetitions": len(values), "distance": "cosine",
                  "eval_clips": values[0][2]}
        for metric in ("rank1", "mAP"):
            scores = [value[1][metric] for value in values]
            record[metric] = float(np.mean(scores))
            record[f"{metric}_seed_sd"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else None
        records.append(record)
    return records, skipped


def plots(out, records, comparisons):
    try:
        import matplotlib
    except ImportError:
        return "Matplotlib unavailable; numeric measurements and metrics were still written."
    previous = {name: os.environ.get(name) for name in ("MPLCONFIGDIR", "XDG_CACHE_HOME")}
    try:
        with tempfile.TemporaryDirectory(prefix="thermal-gait-speed-plots-") as cache:
            os.environ.update(MPLCONFIGDIR=cache, XDG_CACHE_HOME=cache)
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            conditions = ["normal", "bag", "fast"]
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
            for ax, feature, title in zip(axes, ["body_heights_per_frame", "camera_corrected_body_heights_per_frame"],
                                          ["Camera-relative image motion", "Background-translation corrected"]):
                for split, color in [("train", "#8b9aa8"), ("val", "#c27628"), ("test", "#007e7a")]:
                    people = sorted({r["person_id"] for r in records if r["split"] == split})
                    for person in people:
                        values = [next((r[feature] for r in records if r["person_id"] == person and r["condition"] == c), None) for c in conditions]
                        ax.plot(range(3), [np.nan if v is None else v for v in values], "o-", color=color, alpha=.65, ms=3)
                    ax.plot([], [], "o-", color=color, label=split)
                available = sum(r[feature] is not None for r in records)
                ax.set(xticks=range(3), xticklabels=conditions, title=f"{title}\n{available}/{len(records)} recordings measured",
                       ylabel="Projected body heights per source frame")
                ax.grid(axis="y", alpha=.2)
                ax.legend(fontsize=8)
            fig.suptitle("E17: image-plane motion proxies, not metres per second", fontsize=11)
            fig.tight_layout()
            fig.savefig(out / "speed_by_condition.svg")
            plt.close(fig)
            valid = [r for r in comparisons if r["status"] == "ok"]
            if valid:
                fig, axes = plt.subplots(1, 2, figsize=(11, max(3, len(valid) * .14)))
                for ax, condition in zip(axes, ["normal_to_bag", "normal_to_fast"]):
                    subset = [r for r in valid if r["comparison"] == condition]
                    if not subset:
                        ax.set_axis_off()
                        continue
                    colors = ["#007e7a" if r["family"] == "classical speed" else "#8b9aa8" for r in subset]
                    ax.barh(range(len(subset)), [r["rank1"] * 100 for r in subset], color=colors)
                    ax.set(yticks=range(len(subset)), yticklabels=[r["experiment"] for r in subset], xlim=(0, 100),
                           xlabel="Rank-1 (%)", title=condition)
                    ax.tick_params(axis="y", labelsize=7)
                    ax.invert_yaxis()
                fig.suptitle("Same held-out identities; two-person pilot cannot establish superiority", fontsize=10)
                fig.tight_layout()
                fig.savefig(out / "speed_vs_models.svg")
                plt.close(fig)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return None


def run_speed(data_root, inventory_path, cache_root, out, config, protocol, reference_runs=None):
    started = time.perf_counter()
    data_root, inventory_path, cache_root, out = map(Path, (data_root, inventory_path, cache_root, out))
    if out.exists():
        raise FileExistsError("Choose a NEW output directory; existing measurements are immutable")
    manifest_path = cache_root / "split_manifest.json"
    inventory, manifest = read_json(inventory_path), read_json(manifest_path)
    metadata = read_json(cache_root / "preprocessing.json")
    if file_hash(inventory_path) != manifest["inventory_sha256"]:
        raise ValueError("Inventory does not match the prepared manifest")
    if metadata["version"] != preprocessing_version(metadata['config']) or metadata["recipe_hash"] != manifest["recipe_hash"]:
        raise ValueError("Preprocessing provenance mismatch")
    if config["clip_length"] != 16 or config["eval_clips"] != 4:
        raise ValueError("E17 comparison recipe requires 16-frame clips and four evaluation windows")
    camera = config["camera"]
    if camera["min_tracks"] < 3 or camera["max_corners"] < camera["min_tracks"] or camera["background_margin"] < 0:
        raise ValueError("Invalid background tracking configuration")
    for key in ("forward_backward_tolerance", "max_tracking_error", "translation_tolerance"):
        if not np.isfinite(camera[key]) or camera[key] <= 0:
            raise ValueError(f"Invalid {key}")
    rows = manifest["recordings"]
    validate_splits(rows)
    raw = {row["sequence_id"]: row for row in inventory["recordings"]}
    plans = []
    for row in rows:
        source = raw[row["sequence_id"]]
        for key in ("person_id", "source_recording_id", "representation", "condition", "environment"):
            if row[key] != source[key]:
                raise ValueError(f"Inventory/manifest {key} mismatch")
        if row["representation"] != "gray":
            raise ValueError("E17 currently supports audited grayscale inputs")
        refs = {ref["index"]: ref for ref in source["frames"]}
        windows = selected_windows(row["frame_indices"], config["clip_length"], config["eval_clips"],
                                   representation_starts(row, 'thermal', config['clip_length']))
        for index, fingerprint in zip(row["frame_indices"], row["frame_fingerprints"], strict=True):
            if refs[index]["fingerprint"] != fingerprint:
                raise ValueError("Retained raw-frame fingerprint mismatch")
        for index in {i for window in windows for i in window}:
            ref = refs[index]
            path = data_root / (ref["archive"] or ref["path"])
            if not source_exists(data_root, ref):
                raise FileNotFoundError(f"Original frames required before crop/resize; missing {path}")
        cache_path = cache_root / row["cache_path"]
        if file_hash(cache_path) != row["cache_sha256"]:
            raise ValueError("Cached recording checksum mismatch")
        plans.append((row, refs, windows, cache_path))
    references, skipped = matching_reference_results(reference_runs, rows, protocol)
    out.mkdir(parents=True)
    method_files = [Path(__file__), Path(__file__).with_name("speed.py"),
                    Path(__file__).with_name("protocol.py"), Path(__file__).with_name("metrics.py"),
                    Path(__file__).parents[1] / "data/prepare.py", Path(__file__).parents[1] / "data/audit.py",
                    Path(__file__).parents[1] / "data/storage.py",
                    Path(__file__).parents[1] / "data/temporal.py",
                    Path(__file__).parents[1] / "data/splits.py"]
    atomic_json(out / "provenance.json", {
        "method": "E17 classical image-plane centroid speed v1", "config": config, "protocol": protocol,
        "manifest_sha256": file_hash(manifest_path), "inventory_sha256": file_hash(inventory_path),
        "preprocessing": metadata, "source_sha256": {str(p.relative_to(Path(__file__).parents[2])): file_hash(p) for p in method_files},
        "opencv": cv2.__version__, "numpy": np.__version__, "fps": None, "physical_speed_m_s": None,
        "units": "source JPEG pixels/frame and projected body heights/frame; not native sensor pixels or m/s",
        "reference_runs_skipped": skipped,
        "split_leakage_check": "passed", "training": "none", "label_usage": "evaluation and plotting only",
    })
    atomic_json(out / "status.json", {"status": "running", "training": False})
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    measured = []
    try:
        with FrameReader(data_root) as reader:
            for row, refs, windows, cache_path in plans:
                frame_map = {index: i for i, index in enumerate(row["frame_indices"])}
                geometry = {}
                source_refs = sorted(refs.values(), key=lambda r: r['index'])
                positions = {r['index']: p for p, r in enumerate(source_refs)}
                temporal = (TemporalSequence(reader, source_refs, metadata['config'])
                            if metadata['version'] == BACKGROUND_VERSION else None)
                with np.load(cache_path, allow_pickle=False) as cached:
                    if cached["frame_indices"].tolist() != row["frame_indices"]:
                        raise ValueError("Cache frame-index order mismatch")
                    silhouettes = cached["silhouette"]
                    for index in sorted({i for window in windows for i in window}):
                        frame = (temporal.at(positions[index]) if temporal else
                                 foreground_geometry(reader.read(refs[index]), metadata["config"]))
                        if not np.array_equal(frame["silhouette"], silhouettes[frame_map[index]]):
                            raise ValueError("Recomputed foreground differs from the original experiment cache")
                        geometry[index] = frame
                clips = [measure_clip(window, [geometry[i] for i in window], camera) for window in windows]
                record = {key: row[key] for key in ("sequence_id", "source_recording_id", "person_id", "split", "condition", "environment")}
                record["content_fingerprint"] = row.get("content_fingerprint")
                record.update(clips=clips, clip_count=len(clips), distinct_frames=len(geometry),
                              physical_speed_m_s=None, fps=None)
                for feature in [*FEATURES.values(), "camera_corrected_image_px_per_frame"]:
                    values = [clip[feature] for clip in clips]
                    record[feature] = float(np.mean(values)) if all(v is not None for v in values) else None
                record["camera_valid_clips"] = sum(c["camera_correction_status"] == "ok" for c in clips)
                measured.append(record)
                speed = record['image_px_per_frame']
                display = 'unavailable' if speed is None else f'{speed:.4f} px/frame'
                print(f"Measured {len(measured)}/{len(rows)}: {row['sequence_id']}, "
                      f"{display}, camera clips {record['camera_valid_clips']}/{len(clips)}", flush=True)
        all_metrics, comparisons = {}, list(references)
        for experiment, feature in FEATURES.items():
            all_metrics[experiment] = {}
            for split in ("val", "test"):
                result = evaluate_speed([r for r in measured if r["split"] == split], feature, protocol)
                all_metrics[experiment][split] = result
                if split == "test":
                    for task, value in result["comparisons"].items():
                        comparisons.append({"experiment": experiment, "family": "classical speed", "comparison": task,
                                            "group": "fixed deterministic recipe", "status": value["status"],
                                            "repetitions": 1, "distance": result["distance"], "eval_clips": config["eval_clips"],
                                            "rank1": value.get("rank1"), "mAP": value.get("mAP"),
                                            "queries_with_score_ties": value.get("queries_with_score_ties"),
                                            "reason": value.get("reason", "")})
        atomic_json(out / "measurements.json", measured)
        atomic_json(out / "metrics.json", all_metrics)
        write_csv(out / "recording_speeds.csv", measured,
                  ["sequence_id", "person_id", "split", "condition", "clip_count", "distinct_frames", *FEATURES.values(),
                   "camera_corrected_image_px_per_frame", "camera_valid_clips", "fps", "physical_speed_m_s"])
        write_csv(out / "comparison.csv", comparisons,
                  ["experiment", "family", "group", "comparison", "status", "repetitions", "distance", "eval_clips", "rank1", "mAP",
                   "rank1_seed_sd", "mAP_seed_sd", "queries_with_score_ties", "reason"])
        plot_note = plots(out, measured, comparisons)
        lines = ["# Classical speed baseline (E17)", "", "No neural network, fitted identity model or assumed frame rate.", "",
                 "Measurements are image-plane motion proxies in original JPEG pixels/frame and projected body heights/frame, not m/s.",
                 "Body height is a projected mask extent, not an anthropometric measurement. Camera correction models global translation only.",
                 "Four 16-frame windows follow the original evaluation sampling. A robust linear centroid trajectory is fitted per clip; clip speeds are averaged.",
                 "The primary E17_relative_speed uses body-height-normalized camera-relative motion. Pixel and camera-corrected versions are prespecified diagnostics.",
                 "Missing camera estimates remain unavailable; there is no zero-motion fallback or silent test-cohort reduction.",
                 "", "## Test retrieval", "", "| Experiment | Comparison | Rank-1 | mAP | Status |",
                 "|---|---|---:|---:|---|"]
        for record in comparisons:
            numbers = ["—" if record.get(k) is None else f"{record[k]:.4f}" for k in ("rank1", "mAP")]
            lines.append(f"| {record['experiment']} | {record['comparison']} | {numbers[0]} | {numbers[1]} | {record['status']} |")
        lines += ["", "Nearest scalar speed uses absolute difference. Cosine similarity of positive scalars would discard speed magnitude.",
                  "Exact distance ties use expected scores under uniform tie ordering. Existing model metrics retain their recorded tie policy.",
                  "The original two-person test is exploratory; speed varies with condition, perspective, camera motion, segmentation and clothing.",
                  "A speed-only descriptor is not expected to be an invariant identifier. No best variant is selected on this test.",
                  "", "![Motion by condition](speed_by_condition.svg)", "", "![Comparison](speed_vs_models.svg)", "",
                  "Method references: [SciPy Theil–Sen](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.theilslopes.html), "
                  "[OpenCV Lucas–Kanade](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)."]
        if plot_note:
            lines += ["", plot_note]
        (out / "report.md").write_text("\n".join(lines) + "\n")
        atomic_json(out / "status.json", {"status": "completed", "training": False, "recordings": len(measured),
                    "camera_corrected_recordings": sum(r["camera_corrected_body_heights_per_frame"] is not None for r in measured),
                    "wall_seconds": time.perf_counter() - started, "manifest_sha256": file_hash(manifest_path)})
    except BaseException as exc:
        atomic_json(out / "status.json", {"status": "failed", "reason": str(exc), "training": False})
        raise
    return out
