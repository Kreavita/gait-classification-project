"""Classical image-plane translation measurements; not physical walking speed.

No trainable model, identity labels or walking-condition labels enter feature
extraction. Positions are measured before crop/letterboxing. All units remain
per source frame until timing and spatial calibration are independently known.
"""
from __future__ import annotations

from math import comb

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.stats import theilslopes

from thermal_gait.data.prepare import letterbox, valid_starts, retained_geometry, preprocessing_version, RETAIN_VERSION, BACKGROUND_VERSION
from thermal_gait.evaluation.metrics import retrieval
from thermal_gait.evaluation.protocol import protocol_pairs


FEATURES = {
    "E17_pixel_speed": "image_px_per_frame",
    "E17_relative_speed": "body_heights_per_frame",
    "E17_relative_speed_camera": "camera_corrected_body_heights_per_frame",
}


def selected_windows(indices, length=16, count=4, starts=None):
    """Same deterministic, contiguous windows as ClipDataset evaluation."""
    if count < 1 or length < 3:
        raise ValueError("Need at least three frames and one evaluation clip")
    starts = valid_starts(indices, length, 1) if starts is None else np.asarray(starts)
    if not len(starts):
        raise ValueError("No contiguous source-frame window")
    picks = np.linspace(0, len(starts) - 1, min(count, len(starts))).astype(int)
    return [list(map(int, indices[start:start + length])) for start in starts[picks]]


def foreground_geometry(image, cfg):
    """Reproduce thermal-foreground-v2 while retaining original scene positions.

    The runner checks the resulting silhouette against every sampled cached
    silhouette. Existing preprocessing and caches are deliberately unchanged.
    """
    if preprocessing_version(cfg) == BACKGROUND_VERSION:
        raise ValueError('background_v4 requires recording-local TemporalSequence geometry')
    if preprocessing_version(cfg) == RETAIN_VERSION:
        return retained_geometry(image, cfg)
    image = image.convert("L")
    width = cfg.get("work_width", 360)
    height = round(image.height * width / image.width)
    gray = np.asarray(image.resize((width, height), Image.Resampling.BOX)).copy()
    allowed = np.ones_like(gray, dtype=bool)
    for x0, y0, x1, y1 in cfg.get("exclude_regions", []):
        allowed[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = False
    if not allowed.any():
        raise ValueError("No image area remains after overlay exclusion")
    background = int(np.median(gray[allowed]))
    gray[~allowed] = background
    threshold, _ = cv2.threshold(gray[allowed].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((gray > max(threshold, background + cfg.get("minimum_contrast", 15))) & allowed).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [(stats[i, 4], i) for i in range(1, count)
                  if cfg.get("min_area", .002) <= stats[i, 4] / gray.size <= cfg.get("max_area", .4)
                  and stats[i, 3] > stats[i, 2] * 1.1]
    if not candidates:
        raise ValueError("No plausible foreground in a previously retained frame")
    mask = binary_fill_holes(labels == max(candidates)[1])
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if cfg.get("reject_edge", True) and (x0 == 0 or y0 == 0 or x1 == width or y1 == height):
        raise ValueError("Edge foreground in a previously retained frame")
    scale = np.array([image.width / width, image.height / height])
    return {
        "gray": gray, "mask": mask, "allowed": allowed, "scale": scale,
        "centroid": (np.array([xs.mean(), ys.mean()]) + .5) * scale - .5,
        "height": float((y1 - y0) * scale[1]),
        "silhouette": letterbox((mask[y0:y1, x0:x1] * 255).astype(np.uint8),
                                 cfg.get("silhouette_size", [64, 44]), nearest=True),
    }


def background_translation(previous, current, cfg):
    """Sparse Lucas–Kanade background tracks; failure is not zero motion."""
    if previous["gray"].shape != current["gray"].shape or not np.allclose(previous["scale"], current["scale"]):
        raise ValueError("Image dimensions changed within a clip")
    radius = cfg["background_margin"]
    foreground = (previous["mask"] | current["mask"]).astype(np.uint8)
    excluded = cv2.dilate(foreground, np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
    background = previous["allowed"] & current["allowed"] & ~excluded
    # Tracking windows must not include the fixed camera overlays or image edge.
    background = cv2.erode(background.astype(np.uint8), np.ones((21, 21), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
    points = cv2.goodFeaturesToTrack(previous["gray"], maxCorners=cfg["max_corners"],
                                    qualityLevel=.01, minDistance=7, mask=background * 255, blockSize=5)
    minimum = cfg["min_tracks"]
    if points is None or len(points) < minimum:
        return {"status": "unavailable", "reason": "insufficient_background_texture", "tracks": 0}
    options = dict(winSize=(21, 21), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    following, status, error = cv2.calcOpticalFlowPyrLK(previous["gray"], current["gray"], points, None, **options)
    if following is None:
        return {"status": "unavailable", "reason": "forward_tracking_failed", "tracks": 0}
    returned, back_status, _ = cv2.calcOpticalFlowPyrLK(current["gray"], previous["gray"], following, None, **options)
    if returned is None:
        return {"status": "unavailable", "reason": "backward_tracking_failed", "tracks": 0}
    p, q, back = points[:, 0], following[:, 0], returned[:, 0]
    finite = np.isfinite(q).all(1) & np.isfinite(back).all(1)
    rounded = np.rint(np.where(np.isfinite(q), q, -1)).astype(int)
    h, w = background.shape
    inside = (rounded[:, 0] >= 0) & (rounded[:, 0] < w) & (rounded[:, 1] >= 0) & (rounded[:, 1] < h)
    still_background = np.zeros(len(p), dtype=bool)
    still_background[inside] = background[rounded[inside, 1], rounded[inside, 0]] > 0
    good = (status.ravel() > 0) & (back_status.ravel() > 0) & finite & still_background
    good &= np.linalg.norm(back - p, axis=1) <= cfg["forward_backward_tolerance"]
    good &= error.ravel() <= cfg["max_tracking_error"]
    shifts = (q - p)[good]
    if len(shifts) < minimum:
        return {"status": "unavailable", "reason": "insufficient_consistent_tracks", "tracks": len(shifts)}
    median = np.median(shifts, axis=0)
    residuals = np.linalg.norm(shifts - median, axis=1)
    inliers = residuals <= cfg["translation_tolerance"]
    if inliers.sum() < minimum or inliers.mean() < .6:
        return {"status": "unavailable", "reason": "background_not_a_consistent_translation", "tracks": len(shifts)}
    delta = np.median(shifts[inliers], axis=0) * previous["scale"]
    return {"status": "ok", "delta_source_px": delta.tolist(), "tracks": int(inliers.sum()),
            "median_residual_work_px": float(np.median(residuals[inliers]))}


def trajectory_speed(indices, positions, heights):
    """Robust constant-velocity fit to a contiguous clip, in source-image units."""
    t, xy, heights = np.asarray(indices), np.asarray(positions, dtype=float), np.asarray(heights, dtype=float)
    if len(t) < 3 or not np.all(np.diff(t) == 1):
        raise ValueError("Speed fitting requires consecutive source frames")
    if xy.shape != (len(t), 2) or heights.shape != (len(t),) or not np.isfinite(xy).all() or not np.isfinite(heights).all() or (heights <= 0).any():
        raise ValueError("Invalid centroid trajectory or body heights")
    fits = [theilslopes(xy[:, axis], t, method="joint") for axis in (0, 1)]
    velocity = np.array([fit.slope for fit in fits])
    predicted = t[:, None] * velocity + np.array([fit.intercept for fit in fits])
    speed = float(np.linalg.norm(velocity))
    return {"image_px_per_frame": speed, "body_heights_per_frame": speed / float(np.median(heights)),
            "velocity_xy_px_per_frame": velocity.tolist(), "median_body_height_px": float(np.median(heights)),
            "median_fit_residual_px": float(np.median(np.linalg.norm(xy - predicted, axis=1)))}


def measure_clip(indices, frames, cfg):
    if any(not frame.get('mask_valid', True) for frame in frames):
        return {'frame_indices': indices, 'measurement_status': 'unavailable',
                'reason': 'missing_foreground_mask',
                'image_px_per_frame': None, 'body_heights_per_frame': None,
                'camera_corrected_image_px_per_frame': None,
                'camera_corrected_body_heights_per_frame': None,
                'camera_correction_status': 'unavailable'}
    positions = np.stack([frame["centroid"] for frame in frames])
    heights = [frame["height"] for frame in frames]
    measurement = trajectory_speed(indices, positions, heights)
    motion = [background_translation(a, b, cfg) for a, b in zip(frames, frames[1:])]
    corrected = None
    if all(pair["status"] == "ok" for pair in motion):
        offsets = np.vstack([np.zeros(2), np.cumsum([p["delta_source_px"] for p in motion], axis=0)])
        corrected = trajectory_speed(indices, positions - offsets, heights)
    return {"frame_indices": indices, "centroids_source_px": positions.tolist(), "body_heights_px": heights,
            **measurement, "background_motion": motion,
            "camera_corrected_body_heights_per_frame": None if corrected is None else corrected["body_heights_per_frame"],
            "camera_corrected_image_px_per_frame": None if corrected is None else corrected["image_px_per_frame"],
            "camera_correction_status": "ok" if corrected is not None else "unavailable"}


def expected_tie_scores(scores, relevant):
    """Expected ranking metrics under uniform ordering within exact score ties."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    scores, relevant = np.asarray(scores)[order], np.asarray(relevant, dtype=bool)[order]
    if not relevant.any():
        raise ValueError("Expected ranking scores require a genuine gallery match")
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores)) + 1, len(scores)]
    total, before, ap, r1, no_hit5 = int(relevant.sum()), 0, 0., 0., 1.
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        m, k = int(end - start), int(relevant[start:end].sum())
        if start == 0:
            r1 = k / m
        take = min(max(5 - int(start), 0), m)
        no_hit5 *= (comb(m - k, take) / comb(m, take)) if take <= m - k else 0.
        for rank_in_group in range(1, m + 1):
            earlier_in_group = (rank_in_group - 1) * (k - 1) / (m - 1) if m > 1 and k else 0.
            ap += (k / m) * (before + 1 + earlier_in_group) / (start + rank_in_group)
        before += k
    return {"rank1": float(r1), "rank5": float(1 - no_hit5), "mAP": float(ap / total)}


def evaluate_speed(rows, feature, protocol):
    """Use scalar absolute distance, never cosine of a positive 1-D vector."""
    if not rows or len({r["split"] for r in rows}) != 1 or rows[0]["split"] not in {"val", "test"}:
        raise ValueError("Speed retrieval needs one held-out split")
    tasks = {}
    for name, gallery, queries, allowed in protocol_pairs(rows, protocol):
        missing = [rows[i]["sequence_id"] for i in sorted(set(gallery + queries)) if rows[i].get(feature) is None]
        if not gallery or not queries or missing:
            tasks[name] = {"status": "unavailable", "reason": "Missing measurements or condition/environment",
                           "missing_measurements": missing, "gallery_recordings": len(gallery), "queries": len(queries)}
            continue
        values = np.asarray([r.get(feature) if r.get(feature) is not None else np.nan for r in rows], dtype=float)
        used = values[sorted(set(gallery + queries))]
        if not np.isfinite(used).all() or (used < 0).any():
            raise ValueError("Speed features must be finite and nonnegative")
        similarity = -np.abs(values[queries, None] - values[None, gallery])
        qids, gids = [rows[i]["person_id"] for i in queries], np.array([rows[i]["person_id"] for i in gallery])
        result = retrieval(similarity, qids, gids, allowed)
        per_query, ties = [], 0
        for i, identity in enumerate(qids):
            relevant = gids[allowed[i]] == identity
            if not relevant.any():
                continue
            scores = similarity[i, allowed[i]]
            ties += int(len(np.unique(scores)) < len(scores))
            per_query.append({"person_id": identity, **expected_tie_scores(scores, relevant)})
        if per_query:
            identities = sorted({q["person_id"] for q in per_query})
            for metric in ("rank1", "rank5", "mAP"):
                result[metric] = float(np.mean([np.mean([q[metric] for q in per_query if q["person_id"] == p]) for p in identities]))
            result["per_query"] = per_query
        result.update(gallery_recordings=len(gallery), queries_with_score_ties=ties,
                      tie_policy="expected score under uniform ordering of exact ties")
        tasks[name] = result
    return {"split": rows[0]["split"], "feature": feature, "distance": "absolute scalar difference",
            "aggregation": "macro identity", "comparisons": tasks}
