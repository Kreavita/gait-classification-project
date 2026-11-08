"""Read-only verification from ZIP bytes through prepared caches and run metadata.

Outputs only a new verification JSON. Does not extract archives, train models,
change preprocessing or modify existing manifests/caches/runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path, PurePosixPath
import time
import zipfile

import numpy as np
import yaml

from thermal_gait.data.audit import FrameReader, parse_frame
from thermal_gait.data.prepare import preprocess_frame, select_cohort, valid_starts
from thermal_gait.data.splits import make_splits, validate_splits
from thermal_gait.utils import file_hash, object_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def verify_archives(root, inventory, old_audit):
    expected = {(r["archive"], r["path"]): r["fingerprint"]
                for row in inventory for r in row["frames"]}
    require(len(expected) == sum(len(r["frames"]) for r in inventory), "Duplicate inventory path")
    known = {a["name"]: a for a in old_audit["archives"]}
    archives = sorted(root.glob("*.zip"))
    require({p.name for p in archives} == set(known), "Archive set differs from audited set")
    found, results = set(), []
    for path in archives:
        digest = file_hash(path)
        require(digest == known[path.name]["sha256"], f"Archive SHA256 changed: {path.name}")
        with zipfile.ZipFile(path) as z:
            files = [i for i in z.infolist() if not i.is_dir()]
            require(len(files) == known[path.name]["files"], "Archive entry count changed")
            for info in files:
                key = (path.name, info.filename)
                require(key not in found, "Duplicate ZIP member path")
                require(key in expected, "ZIP file missing from inventory")
                require(not (info.flag_bits & 1), "Encrypted archive entry")
                found.add(key)
            results.append({"archive": path.name, "files": len(files), "sha256": digest,
                            "compressed_bytes": path.stat().st_size})
        print(f"Archive header and SHA256 verified: {path.name}", flush=True)
    require(found == set(expected), "Inventory references files absent from ZIPs")
    return results


def verify_recording(root, cache, row, pre, rejected, clip_length):
    sid = row["sequence_id"]
    indices = [r["index"] for r in row["frames"]]
    require(indices == sorted(set(indices)), f"Non-numeric or duplicate frame order: {sid}")
    require(len(indices) == row["num_frames"], f"Wrong frame count: {sid}")
    require(object_hash([r["fingerprint"] for r in row["frames"]]) == row["content_fingerprint"],
            f"Content fingerprint mismatch: {sid}")
    grayscale = row["representation"] == "gray"
    cached_path = cache / (sid + ".npz")
    saved, arrays = None, None
    if grayscale and cached_path.exists():
        saved = read_json(cached_path.with_suffix(".json"))
        require(file_hash(cached_path) == saved["cache_sha256"], f"Cache SHA256 changed: {sid}")
        with np.load(cached_path, allow_pickle=False) as data:
            require(set(data.files) == {"thermal", "silhouette", "context", "frame_indices"},
                    f"Unexpected NPZ keys: {sid}")
            arrays = {k: data[k] for k in data.files}
        require(arrays["frame_indices"].tolist() == saved["frame_indices"], f"Cache indices mismatch: {sid}")
    reasons, shapes, kept = Counter(), Counter(), []
    with FrameReader(root) as reader:
        for ref in row["frames"]:
            meta = parse_frame(ref["path"])
            for key in ("person_id", "source_recording_id", "representation", "condition", "environment"):
                require(meta[key] == row[key], f"Path grouping mismatch: {sid}, {key}")
            require(int(PurePosixPath(ref["path"]).stem) == ref["index"], f"Frame index mismatch: {sid}")
            # ZipFile.read validates each entry CRC; FrameReader checks SHA256
            # and fully decodes with Pillow before returning a copied RGB image.
            image = reader.read(ref)
            shapes[image.size] += 1
            if grayscale:
                result, reason = preprocess_frame(image, pre)
                if reason:
                    reasons[reason] += 1
                if result is not None:
                    pos = len(kept)
                    kept.append(ref["index"])
                    if arrays is not None:
                        require(pos < len(arrays["frame_indices"]), f"Extra accepted frame: {sid}")
                        require(arrays["frame_indices"][pos] == ref["index"], f"Accepted frame order mismatch: {sid}")
                        for key in ("thermal", "silhouette", "context"):
                            require(np.array_equal(result[key], arrays[key][pos]),
                                    f"Pixel mismatch: {sid}, frame={ref['index']}, representation={key}")
    require(set(shapes) == {(row["width"], row["height"])}, f"Image dimensions mismatch: {sid}")
    gap_count = max(indices) + 1 - len(indices)
    require(bool(gap_count) == ("frame_index_gaps" in row["quality_flags"]), f"Wrong gap flag: {sid}")
    archives = sorted({r["archive"] for r in row["frames"]})
    require((len(archives) > 1) == ("spans_archives" in row["quality_flags"]), f"Wrong shard flag: {sid}")
    if grayscale:
        eligible = bool(len(valid_starts(kept, clip_length)))
        if saved:
            require(eligible, f"Cached recording has no valid clip: {sid}")
            require(kept == saved["frame_indices"], f"Retained frame list mismatch: {sid}")
            require(len(kept) == saved["num_valid_frames"], f"Retained frame count mismatch: {sid}")
            require(dict(reasons) == saved["preprocessing_rejections"], f"Rejection reasons mismatch: {sid}")
            fingerprints = {r["index"]: r["fingerprint"] for r in row["frames"]}
            require(saved["frame_fingerprints"] == [fingerprints[i] for i in kept], f"Cache/source mismatch: {sid}")
        else:
            require(not eligible, f"Eligible recording missing from cache: {sid}")
            old = rejected[sid]
            require(old["reason"] == "no_contiguous_clip", f"Unexpected rejection: {sid}")
            require(old["valid_frames"] == len(kept) and old["rejections"] == dict(reasons),
                    f"Recorded exclusion differs from fresh preprocessing: {sid}")
    return {"sequence_id": sid, "representation": row["representation"], "frames_checked": len(indices),
            "missing_frame_indices": gap_count, "archives": archives,
            "fresh_accepted_frames": len(kept) if grayscale else None,
            "frame_rejections": dict(reasons),
            "cached_frames_pixel_verified": len(kept) if saved else 0,
            "cache_sha256": saved["cache_sha256"] if saved else None}


def verify_runs(root, runs, manifest):
    local = {r["sequence_id"]: r for r in manifest["recordings"] if r["split"] == "test"}
    train = {r["person_id"] for r in manifest["recordings"] if r["split"] == "train"}
    results, hashes = [], set()
    for path in sorted(runs.glob("*/full/test_recordings.json")):
        rows = read_json(path)
        require({r["sequence_id"] for r in rows} == set(local), "Run test cohort differs from local cohort")
        for row in rows:
            for key in ("person_id", "source_recording_id", "condition", "split", "representation",
                        "frame_indices", "frame_fingerprints", "content_fingerprint"):
                require(row[key] == local[row["sequence_id"]][key], f"Run/local mismatch: {key}")
        provenance = read_json(path.parent / "data_provenance.json")
        require(set(provenance["training_identities"]) == train, "Run training identities differ")
        hashes.add(provenance["manifest_sha256"])
        source = read_json(path.parent / "source_snapshot.json")
        for name in ("src/thermal_gait/data/audit.py", "src/thermal_gait/data/prepare.py",
                     "src/thermal_gait/data/dataset.py", "src/thermal_gait/data/splits.py",
                     "src/thermal_gait/training/runner.py"):
            require(file_hash(root / name) == source["files"][name], f"Run source differs: {name}")
        cfg = yaml.safe_load((path.parent / "run_config.yaml").read_text())
        require(cfg["data"]["clip_length"] == 16 and cfg["data"].get("stride", 1) == 1,
                "Unexpected run clip sampling")
        require(cfg["data"]["representation"] in {"thermal", "silhouette", "context"},
                "Unexpected representation")
        results.append({"run": path.parent.parent.name, "representation": cfg["data"]["representation"],
                        "test_recordings_verified": len(rows)})
    require(bool(results), "No completed run metadata found")
    require(len(hashes) == 1, "Runs used different manifests")
    return {"completed_runs_verified": len(results), "manifest_sha256": next(iter(hashes)),
            "records": results, "scope": "Copied run metadata, not direct access to remote Coder cache files"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--runs-root", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are refused")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    require(args.workers >= 1, "workers must be positive")
    require(not args.out.exists(), "Output already exists; choose a new directory")
    args.out.mkdir(parents=True)
    start = time.monotonic()
    inventory = read_json(args.manifest_root / "inventory.json")["recordings"]
    manifest = read_json(args.cache_root / "split_manifest.json")
    pre = read_json(args.cache_root / "preprocessing.json")
    require(pre["recipe_hash"] == manifest["recipe_hash"], "Cache recipe metadata mismatch")
    validate_splits(manifest["recordings"])
    archives = verify_archives(args.data_root, inventory, read_json(args.manifest_root / "audit.json"))
    results, rejected = [], {r["sequence_id"]: r for r in manifest["rejected"]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(verify_recording, args.data_root, args.cache_root, row, pre["config"],
                               rejected, pre["cohort"]["minimum_clip_length"]) for row in inventory]
        for future in as_completed(futures):
            results.append(future.result())
            print(f"Verified {len(results)}/{len(inventory)} recordings; "
                  f"{sum(r['frames_checked'] for r in results)} decoded frames", flush=True)
    prepared = [read_json(args.cache_root / (r["sequence_id"] + ".json"))
                for r in results if r["cached_frames_pixel_verified"]]
    selected, excluded = select_cohort(prepared, pre["cohort"]["required_conditions"])
    assigned = make_splits(selected, pre["split"]["seed"], pre["split"]["fractions"])
    require(sorted(assigned, key=lambda r: r["sequence_id"]) ==
            sorted(manifest["recordings"], key=lambda r: r["sequence_id"]), "Cohort/split reconstruction differs")
    require({r["sequence_id"] for r in excluded} ==
            {r["sequence_id"] for r in manifest["rejected"] if r["reason"] == "incomplete_condition_cohort"},
            "Condition-cohort exclusions differ")
    root = Path(__file__).resolve().parents[2]
    runs = verify_runs(root, args.runs_root, manifest) if args.runs_root else None
    report = {"status": "passed", "elapsed_seconds": time.monotonic() - start,
              "archives": archives, "all_zip_entries_accounted_for": True,
              "zip_crc_and_frame_sha256_checked": True, "all_images_fully_decoded": True,
              "decoded_frames": sum(r["frames_checked"] for r in results),
              "cached_frames_pixel_verified": sum(r["cached_frames_pixel_verified"] for r in results),
              "grayscale_frames_reprocessed": sum(r["frames_checked"] for r in results if r["representation"] == "gray"),
              "cohort_and_split_reconstructed": True, "split_leakage_check": "passed",
              "inventory_sha256": file_hash(args.manifest_root / "inventory.json"),
              "cache_manifest_sha256": file_hash(args.cache_root / "split_manifest.json"),
              "recordings": sorted(results, key=lambda r: r["sequence_id"]), "run_metadata": runs}
    target = args.out / "verification.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {target}; elapsed={report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
