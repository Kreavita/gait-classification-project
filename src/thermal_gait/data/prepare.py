from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes

from thermal_gait.data.audit import FrameReader
from thermal_gait.data.splits import coverage, make_splits
from thermal_gait.utils import atomic_json, file_hash, object_hash

PREPROCESS_VERSION = "thermal-foreground-v2"


def letterbox(image, size, nearest=False):
    """Resize without stretching; size is (height, width)."""
    height, width = size
    h, w = image.shape[:2]
    scale = min(height / h, width / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    out = np.zeros((height, width), dtype=np.uint8)
    y, x = (height - new_h) // 2, (width - new_w) // 2
    out[y:y + new_h, x:x + new_w] = resized
    return out


def preprocess_frame(image, cfg):
    # JPEG luminance is display intensity, not radiometric temperature.
    image = image.convert("L")
    work_width = cfg.get("work_width", 360)
    work_height = round(image.height * work_width / image.width)
    gray = np.asarray(image.resize((work_width, work_height), Image.Resampling.BOX)).copy()
    allowed = np.ones_like(gray, dtype=bool)
    for x0, y0, x1, y1 in cfg.get("exclude_regions", []):
        allowed[int(y0 * work_height):int(y1 * work_height),
                int(x0 * work_width):int(x1 * work_width)] = False
    background = int(np.median(gray[allowed]))
    gray[~allowed] = background
    threshold, _ = cv2.threshold(gray[allowed].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((gray > max(threshold, background + cfg.get("minimum_contrast", 15))) & allowed).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        fraction = area / gray.size
        if cfg.get("min_area", 0.002) <= fraction <= cfg.get("max_area", 0.4) and h > w * 1.1:
            candidates.append((area, i))
    if not candidates:
        return None, "no_plausible_foreground"
    _, component = max(candidates)
    mask = binary_fill_holes(labels == component).astype(np.uint8)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    edge = y0 == 0 or y1 == work_height or x0 == 0 or x1 == work_width
    if edge and cfg.get("reject_edge", True):
        return None, "foreground_touches_edge"
    sil = (mask[y0:y1, x0:x1] * 255).astype(np.uint8)
    thermal = (gray * mask)[y0:y1, x0:x1]
    context = gray.copy()
    context[mask.astype(bool)] = background
    return {
        "thermal": letterbox(thermal, cfg.get("thermal_size", [128, 128])),
        "silhouette": letterbox(sil, cfg.get("silhouette_size", [64, 44]), nearest=True),
        "context": letterbox(context, cfg.get("thermal_size", [128, 128])),
    }, "edge_foreground" if edge else None


def valid_starts(indices, clip_length, stride=1):
    if clip_length < 1 or stride < 1:
        raise ValueError("Clip length and stride must be positive")
    indices = np.asarray(indices)
    span = (clip_length - 1) * stride + 1
    if len(indices) < span:
        return np.empty(0, dtype=np.int64)
    # No clip may bridge a missing or rejected source frame.
    bad = np.concatenate(([0], np.cumsum(np.diff(indices) != 1)))
    starts = np.arange(len(indices) - span + 1)
    return starts[(bad[starts + span - 1] - bad[starts]) == 0]


def select_cohort(rows, required_conditions):
    """Select once using data quality/coverage only, before assigning any split."""
    required = set(required_conditions)
    if required - {"normal", "bag", "fast"}:
        raise ValueError("Unknown required condition")
    by_person = defaultdict(set)
    for row in rows:
        by_person[row["person_id"]].add(row["condition"])
    eligible = {person for person, conditions in by_person.items() if required <= conditions}
    selected = [r for r in rows if r["person_id"] in eligible]
    excluded = [
        {"sequence_id": r["sequence_id"], "reason": "incomplete_condition_cohort",
         "missing_conditions": sorted(required - by_person[r["person_id"]])}
        for r in rows if r["person_id"] not in eligible
    ]
    return selected, excluded


def prepare(cfg):
    root = Path(cfg["data_root"]).resolve()
    inventory_path = Path(cfg["inventory"])
    inventory = json.loads(inventory_path.read_text())
    if inventory.get("training_blockers"):
        raise ValueError("Audit blocks training: " + ", ".join(inventory["training_blockers"]))
    cache = Path(cfg["cache_root"])
    cache.mkdir(parents=True, exist_ok=True)
    pre = cfg["preprocessing"]
    split_spec = {"seed": cfg.get("split_seed", 42), "fractions": cfg.get("split_fractions", [0.7, 0.15, 0.15])}
    split_spec["stratify_environment"] = cfg.get("stratify_environment", False)
    cohort_spec = {"minimum_clip_length": cfg.get("minimum_clip_length", 16),
                   "required_conditions": cfg.get("required_conditions", [])}
    recipe = object_hash({"version": PREPROCESS_VERSION, "preprocessing": pre, "split": split_spec,
                          "cohort": cohort_spec, "inventory_hash": file_hash(inventory_path),
                          "representation": cfg["representation"]})
    metadata = cache / "preprocessing.json"
    if metadata.exists() and json.loads(metadata.read_text())["recipe_hash"] != recipe:
        raise ValueError("Cache recipe changed. Use a new cache_root; existing caches are immutable.")
    atomic_json(metadata, {"recipe_hash": recipe, "version": PREPROCESS_VERSION, "config": pre,
                           "split": split_spec, "cohort": cohort_spec})
    source_rows = [r for r in inventory["recordings"] if r["representation"] == cfg["representation"]]
    prepared, rejected = [], []
    qc_dir = cache / "qc"
    qc_dir.mkdir(exist_ok=True)
    with FrameReader(root) as reader:
        for n, row in enumerate(source_rows):
            if any(flag in row["quality_flags"] for flag in ["decode_error", "inconsistent_dimensions"]):
                rejected.append({"sequence_id": row["sequence_id"], "reason": row["quality_flags"]})
                continue
            target = cache / (row["sequence_id"] + ".npz")
            sidecar = target.with_suffix(".json")
            if target.exists() and sidecar.exists():
                saved = json.loads(sidecar.read_text())
                if saved["recipe_hash"] != recipe or saved["cache_sha256"] != file_hash(target):
                    raise ValueError(f"Invalid cached sequence {row['sequence_id']}")
                prepared.append(saved)
                continue
            arrays = {"thermal": [], "silhouette": [], "context": []}
            indices, reasons = [], {}
            for ref in row["frames"]:
                result, reason = preprocess_frame(reader.read(ref), pre)
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
                if result is not None:
                    indices.append(ref["index"])
                    for key in arrays:
                        arrays[key].append(result[key])
            if not len(valid_starts(indices, cfg.get("minimum_clip_length", 16))):
                rejected.append({"sequence_id": row["sequence_id"], "reason": "no_contiguous_clip",
                                 "valid_frames": len(indices), "rejections": reasons})
                continue
            values = {key: np.stack(value) for key, value in arrays.items()}
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, **values, frame_indices=np.asarray(indices))
            os.replace(temp, target)
            saved = {k: v for k, v in row.items() if k != "frames"}
            kept_indices = set(indices)
            saved.update({
                "cache_path": target.name, "num_valid_frames": len(indices),
                "frame_indices": indices, "preprocessing_rejections": reasons,
                "recipe_hash": recipe, "cache_sha256": file_hash(target),
                "frame_fingerprints": [ref["fingerprint"] for ref in row["frames"] if ref["index"] in kept_indices],
            })
            atomic_json(sidecar, saved)
            prepared.append(saved)
            # One sheet per recording, deliberately pseudonymous.
            picks = np.linspace(0, len(indices) - 1, min(8, len(indices))).astype(int)
            sheet = Image.new("L", (128 * len(picks), 280))
            draw = ImageDraw.Draw(sheet)
            for col, i in enumerate(picks):
                sheet.paste(Image.fromarray(values["thermal"][i]).resize((128, 128)), (128 * col, 20))
                sheet.paste(Image.fromarray(values["silhouette"][i]).resize((88, 128)), (128 * col + 20, 152))
                draw.text((128 * col + 3, 3), str(indices[i]), fill=255)
            sheet.save(qc_dir / (row["sequence_id"] + ".png"))
            print(f"Prepared {n + 1}/{len(source_rows)}: {row['sequence_id']} ({len(indices)} frames)", flush=True)
    selected, excluded = select_cohort(prepared, cohort_spec["required_conditions"])
    cohort_hash = object_hash(sorted(r["sequence_id"] for r in selected))
    assigned = make_splits(selected, split_spec["seed"], split_spec["fractions"], split_spec["stratify_environment"])
    manifest = {
        "schema_version": 2, "recipe_hash": recipe, "inventory_sha256": file_hash(inventory_path),
        "split_seed": split_spec["seed"], "split_fractions": split_spec["fractions"],
        "cohort_spec": cohort_spec, "cohort_sha256": cohort_hash,
        "recordings": assigned, "rejected": rejected + excluded,
        "quality_accepted_recordings": len(prepared), "coverage": coverage(assigned),
    }
    # Prevent changing the identity split by re-running with another seed into the same cache.
    manifest_path = cache / "split_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Manifest changed. Use a new cache_root to create a different split.")
    atomic_json(manifest_path, manifest)
    return manifest
