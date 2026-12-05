from __future__ import annotations

import json
import os
from html import escape
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes

from thermal_gait.data.audit import FrameReader
from thermal_gait.data.splits import coverage, make_splits
from thermal_gait.utils import atomic_json, file_hash, object_hash
from thermal_gait.data.temporal import VERSION as BACKGROUND_VERSION, TemporalSequence

PREPROCESS_VERSION = "thermal-foreground-v2"
RETAIN_VERSION = 'thermal-retain-v3'


def preprocessing_version(cfg):
    mode = cfg.get('mode', 'foreground_v2')
    if mode not in {'foreground_v2', 'retain_v3', 'background_v4'}:
        raise ValueError('Unknown preprocessing mode: ' + str(mode))
    if mode == 'background_v4':
        return BACKGROUND_VERSION
    return RETAIN_VERSION if mode == 'retain_v3' else PREPROCESS_VERSION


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


def preprocess_frame(image, cfg, geometry=None):
    version = preprocessing_version(cfg)
    if version in {RETAIN_VERSION, BACKGROUND_VERSION}:
        if version == BACKGROUND_VERSION and geometry is None:
            raise ValueError('background_v4 requires recording-local TemporalSequence geometry')
        geometry = geometry if geometry is not None else retained_geometry(image, cfg)
        gray, mask = geometry['gray'], geometry['mask']
        context = gray.copy()
        context[mask] = (geometry['background_image'][mask] if 'background_image' in geometry
                         else geometry['background'])
        return {
            # Preserve the actual scene, including cold clothing/bags. No mask multiplication.
            'thermal': letterbox(gray, cfg.get('thermal_size', [128, 128])),
            'silhouette': geometry['silhouette'],
            'context': letterbox(context, cfg.get('thermal_size', [128, 128])),
            'mask_valid': geometry['mask_valid'],
            'visual_signal': geometry['visual_signal'],
        }, geometry['quality_flag']
    geometry = foreground_geometry(image, cfg)
    reason = geometry["quality_flag"]
    if not geometry["mask_valid"]:
        return None, reason
    gray, mask = geometry["gray"], geometry["mask"]
    x0, y0, x1, y1 = geometry["box"]
    context = gray.copy()
    context[mask] = geometry["background"]
    return {
        "thermal": letterbox((gray * mask)[y0:y1, x0:x1], cfg.get("thermal_size", [128, 128])),
        "silhouette": geometry["silhouette"],
        "context": letterbox(context, cfg.get("thermal_size", [128, 128])),
    }, reason


def foreground_geometry(image, cfg):
    """Expose the original bright-foreground mask and crop for diagnostics."""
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
    empty = dict(gray=gray, background=background, mask=np.zeros_like(gray, dtype=bool),
                 mask_valid=False, box=None, silhouette=None)
    if not candidates:
        return dict(empty, quality_flag="no_plausible_foreground")
    _, component = max(candidates)
    mask = binary_fill_holes(labels == component)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    edge = y0 == 0 or y1 == work_height or x0 == 0 or x1 == work_width
    if edge and cfg.get("reject_edge", True):
        return dict(empty, quality_flag="foreground_touches_edge")
    silhouette = letterbox((mask[y0:y1, x0:x1] * 255).astype(np.uint8),
                           cfg.get("silhouette_size", [64, 44]), nearest=True)
    return dict(gray=gray, background=background, mask=mask, mask_valid=True,
                box=(x0, y0, x1, y1), silhouette=silhouette,
                quality_flag="edge_foreground" if edge else None)


def retained_geometry(image, cfg):
    """Full-scene intensity and optional heuristic mask; never invent missing silhouettes.

    Both display polarities are considered. A detection remains a heuristic, not
    verified person segmentation. The same function supplies E17 scene geometry.
    """
    image = image.convert('L')
    width = cfg.get('work_width', 360)
    height = max(1, round(image.height * width / image.width))
    gray = np.asarray(image.resize((width, height), Image.Resampling.BOX)).copy()
    allowed = np.ones_like(gray, dtype=bool)
    for x0, y0, x1, y1 in cfg.get('exclude_regions', []):
        allowed[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = False
    if not allowed.any():
        raise ValueError('No image area remains after overlay exclusion')
    background = int(np.median(gray[allowed]))
    visual_signal = bool(np.ptp(gray[allowed]) > 0)
    gray[~allowed] = background
    candidates = []
    for polarity in (1, -1):
        signal = gray if polarity == 1 else 255 - gray
        base = background if polarity == 1 else 255 - background
        threshold, _ = cv2.threshold(signal[allowed].reshape(-1, 1), 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = ((signal > max(threshold, base + cfg.get('mask_minimum_contrast', 3))) & allowed).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        binary[~allowed] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if (cfg.get('mask_min_area', .001) <= area / gray.size <= cfg.get('mask_max_area', .55)
                    and h >= cfg.get('mask_min_height_width_ratio', .5) * w):
                candidates.append((int(area), polarity, labels == i))
    mask = np.zeros_like(gray, dtype=bool)
    silhouette = np.zeros(cfg.get('silhouette_size', [64, 44]), dtype=np.uint8)
    centroid, body_height = None, None
    flag = 'no_mask' if visual_signal else 'flat_frame'
    scale = np.array([image.width / width, image.height / height])
    if candidates:
        # Stable area ranking; prefer bright polarity only on an exact area tie.
        _, polarity, selected = max(candidates, key=lambda c: (c[0], c[1]))
        mask = binary_fill_holes(selected) & allowed
        ys, xs = np.where(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        silhouette = letterbox((mask[y0:y1, x0:x1] * 255).astype(np.uint8),
                                cfg.get('silhouette_size', [64, 44]), nearest=True)
        centroid = (np.array([xs.mean(), ys.mean()]) + .5) * scale - .5
        body_height = float((y1 - y0) * scale[1])
        edge = x0 == 0 or y0 == 0 or x1 == width or y1 == height
        flag = ('edge_' if edge else '') + ('dark_mask' if polarity == -1 else 'bright_mask')
    return dict(gray=gray, allowed=allowed, mask=mask, silhouette=silhouette,
                mask_valid=bool(mask.any()), visual_signal=visual_signal, background=background,
                centroid=centroid, height=body_height, scale=scale, quality_flag=flag)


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


def representation_starts(row, representation, clip_length, stride=1):
    """All contiguous scene clips; mask-dependent inputs require accepted masks."""
    starts = valid_starts(row['frame_indices'], clip_length, stride)
    if representation == 'thermal' and 'visual_signal_indices' in row:
        signal = np.isin(row['frame_indices'], row['visual_signal_indices'])
        starts = starts[signal[starts[:, None] + np.arange(clip_length) * stride].any(axis=1)]
    if representation in {'silhouette', 'context'} and 'mask_valid_indices' in row:
        valid = np.isin(row['frame_indices'], row['mask_valid_indices'])
        offsets = np.arange(clip_length) * stride
        starts = starts[valid[starts[:, None] + offsets].all(axis=1)]
    return starts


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
    version = preprocessing_version(pre)
    split_spec = {"seed": cfg.get("split_seed", 42), "fractions": cfg.get("split_fractions", [0.7, 0.15, 0.15])}
    split_spec["stratify_environment"] = cfg.get("stratify_environment", False)
    cohort_spec = {"minimum_clip_length": cfg.get("minimum_clip_length", 16),
                   "required_conditions": cfg.get("required_conditions", [])}
    recipe = object_hash({"version": version, "preprocessing": pre, "split": split_spec,
                          "cohort": cohort_spec, "inventory_hash": file_hash(inventory_path),
                          "representation": cfg["representation"]})
    metadata = cache / "preprocessing.json"
    if metadata.exists() and json.loads(metadata.read_text())["recipe_hash"] != recipe:
        raise ValueError("Cache recipe changed. Use a new cache_root; existing caches are immutable.")
    atomic_json(metadata, {"recipe_hash": recipe, "version": version, "config": pre,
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
            indices, reasons, mask_valid_indices, visual_signal_indices = [], {}, [], []
            has_visual_signal = False
            if version == BACKGROUND_VERSION and not len(valid_starts(
                    [ref['index'] for ref in row['frames']], cfg.get('minimum_clip_length', 16))):
                rejected.append({'sequence_id': row['sequence_id'], 'reason': 'no_contiguous_clip',
                                 'valid_frames': len(row['frames']), 'rejections': {}})
                continue
            temporal = TemporalSequence(reader, row['frames'], pre) if version == BACKGROUND_VERSION else None
            qc_positions = set(np.linspace(0, len(row['frames']) - 1, min(8, len(row['frames']))).astype(int))
            qc_geometry, mask_diagnostics = {}, []
            for position, ref in enumerate(row["frames"]):
                geometry = temporal.at(position) if temporal else None
                result, reason = preprocess_frame(None if temporal else reader.read(ref), pre, geometry)
                if temporal:
                    mask_diagnostics.append({'index': ref['index'], 'reason': reason,
                        'candidate_count': geometry['candidate_count'],
                        'changed_fraction': geometry['changed_fraction'],
                        'exposure_offset': geometry['exposure_offset']})
                    if position in qc_positions:
                        qc_geometry[position] = geometry
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
                if result is not None:
                    indices.append(ref["index"])
                    has_visual_signal |= result.get('visual_signal', True)
                    if result.get('visual_signal', True):
                        visual_signal_indices.append(ref['index'])
                    if result.get('mask_valid', True):
                        mask_valid_indices.append(ref['index'])
                    for key in arrays:
                        arrays[key].append(result[key])
            if version in {RETAIN_VERSION, BACKGROUND_VERSION} and not has_visual_signal:
                rejected.append({'sequence_id': row['sequence_id'], 'reason': 'no_visual_signal',
                                 'valid_frames': len(indices), 'rejections': reasons})
                continue
            if not len(valid_starts(indices, cfg.get("minimum_clip_length", 16))):
                rejected.append({"sequence_id": row["sequence_id"], "reason": "no_contiguous_clip",
                                 "valid_frames": len(indices), "rejections": reasons})
                continue
            if version in {RETAIN_VERSION, BACKGROUND_VERSION} and not len(representation_starts(
                    {'frame_indices': indices, 'visual_signal_indices': visual_signal_indices},
                    'thermal', cfg.get('minimum_clip_length', 16))):
                rejected.append({'sequence_id': row['sequence_id'], 'reason': 'no_contiguous_signal_clip',
                                 'valid_frames': len(indices), 'rejections': reasons})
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
            if version in {RETAIN_VERSION, BACKGROUND_VERSION}:
                saved['mask_valid_indices'] = mask_valid_indices
                saved['visual_signal_indices'] = visual_signal_indices
                saved['thermal_input'] = 'full_scene_with_overlay_exclusion'
            if temporal:
                saved['background_estimation'] = temporal.tracker.summary
                saved['mask_diagnostics'] = mask_diagnostics
            atomic_json(sidecar, saved)
            prepared.append(saved)
            # One sheet per recording, deliberately pseudonymous.
            picks = np.linspace(0, len(indices) - 1, min(8, len(indices))).astype(int)
            sheet = Image.new("RGB", (128 * len(picks), 560 if temporal else 280))
            draw = ImageDraw.Draw(sheet)
            for col, i in enumerate(picks):
                sheet.paste(Image.fromarray(values["thermal"][i]).resize((128, 128)), (128 * col, 20))
                sheet.paste(Image.fromarray(values["silhouette"][i]).resize((88, 128)), (128 * col + 20, 152))
                label = str(indices[i]) + (' NO MASK' if indices[i] not in mask_valid_indices else '')
                draw.text((128 * col + 3, 3), label, fill='white')
                if temporal:
                    g = qc_geometry[i]
                    sheet.paste(Image.fromarray(letterbox(g['background_image'], [128, 128])).convert('RGB'), (128 * col, 292))
                    sheet.paste(Image.fromarray(letterbox(np.minimum(g['difference'].astype(np.uint16)*4, 255).astype(np.uint8), [128, 128])).convert('RGB'), (128 * col, 432))
                    ys, xs = np.where(g['mask'])
                    if len(xs):
                        th, tw = values['thermal'][i].shape
                        factor = min(tw/g['gray'].shape[1], th/g['gray'].shape[0])
                        dx = (tw-round(g['gray'].shape[1]*factor))//2
                        dy = (th-round(g['gray'].shape[0]*factor))//2
                        draw.rectangle((128*col+(dx+xs.min()*factor)*128/tw, 20+(dy+ys.min()*factor)*128/th,
                                        128*col+(dx+(xs.max()+1)*factor)*128/tw,
                                        20+(dy+(ys.max()+1)*factor)*128/th), outline='#45f0bb')
                    draw.text((128*col+3, 280), 'background', fill='white')
                    draw.text((128*col+3, 420), 'difference x4', fill='white')
            sheet.save(qc_dir / (row["sequence_id"] + ".png"))
            print(f"Prepared {n + 1}/{len(source_rows)}: {row['sequence_id']} ({len(indices)} frames)", flush=True)
    selected, excluded = select_cohort(prepared, cohort_spec["required_conditions"])
    # Persist quality diagnostics even if split assignment or later validation fails.
    def environment_counts(records):
        return {env: {'identities': len({r['person_id'] for r in records if r['environment'] == env}),
                      'recordings': sum(r['environment'] == env for r in records)}
                for env in sorted({r['environment'] for r in source_rows})}
    by_id = {r['sequence_id']: r for r in source_rows}
    diagnostics = {
        'recipe_hash': recipe,
        'source': environment_counts(source_rows),
        'quality_accepted': environment_counts(prepared),
        'cohort_selected': environment_counts(selected),
        'rejected': [{**r, 'environment': by_id[r['sequence_id']]['environment']} for r in rejected + excluded],
        'accepted_frame_rejections': {r['sequence_id']: r.get('preprocessing_rejections', {}) for r in prepared},
        'representation_coverage': {rep: environment_counts([
            r for r in selected if len(representation_starts(r, rep, cohort_spec['minimum_clip_length']))])
            for rep in ('thermal', 'silhouette', 'context')},
    }
    diagnostics_path = cache / 'preparation_diagnostics.json'
    atomic_json(diagnostics_path, diagnostics)
    cards = []
    for row in prepared:
        sequence = escape(row['sequence_id'], quote=True)
        mask_count = len(row.get('mask_valid_indices', row['frame_indices']))
        cards.append(f'<article><h2>{sequence}</h2><p>{escape(row["environment"])} / '
                     f'{escape(row["condition"])}; {len(row["frame_indices"])} frames; '
                     f'{mask_count} detected masks</p><a href="{sequence}.png">'
                     f'<img loading="lazy" src="{sequence}.png" alt="Scene and mask samples"></a></article>')
    (qc_dir / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>Preprocessing review</title><style>body{font:16px sans-serif;margin:2rem;background:#eee}'
        'article{background:white;padding:1rem;margin:1rem 0}img{max-width:100%;height:auto}h2{font-size:1rem}</style>'
        '<h1>Preprocessing review</h1><p>Row 1: intensity input. Row 2: detected mask. '
        'Background-v4 adds rows 3/4: estimated background and absolute difference (display x4). '
        'NO MASK frames are retained for thermal models but excluded from mask-dependent clips. '
        'Detections are heuristic and require visual assessment.</p>' + ''.join(cards) + '</html>')
    print('Preparation coverage: ' + json.dumps({k: diagnostics[k] for k in ('source', 'quality_accepted', 'cohort_selected')}), flush=True)
    print(f'Preparation diagnostics: {diagnostics_path}', flush=True)
    cohort_hash = object_hash(sorted(r["sequence_id"] for r in selected))
    assigned = make_splits(selected, split_spec["seed"], split_spec["fractions"], split_spec["stratify_environment"])
    diagnostics['splits'] = {s: environment_counts([r for r in assigned if r['split'] == s])
                             for s in ('train', 'val', 'test')}
    atomic_json(diagnostics_path, diagnostics)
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
