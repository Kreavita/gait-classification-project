"""Deterministic, recording-local background subtraction and component tracking.

Offline preprocessing: the background uses uniformly sampled frames from the
whole recording, including future frames. No labels or other recordings enter.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

VERSION = 'thermal-background-v4'


def scene(image, cfg):
    width = int(cfg.get('work_width', 360))
    height = max(1, round(image.height * width / image.width))
    gray = np.asarray(image.convert('L').resize((width, height), Image.Resampling.BOX)).copy()
    allowed = np.ones_like(gray, dtype=bool)
    for x0, y0, x1, y1 in cfg.get('exclude_regions', []):
        allowed[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = False
    if not allowed.any():
        raise ValueError('No image area remains after overlay exclusion')
    gray[~allowed] = int(np.median(gray[allowed]))
    scale = np.array([image.width / width, image.height / height])
    return gray, allowed, scale


class BackgroundTracker:
    def __init__(self, reader, refs, cfg):
        self.cfg = cfg
        count = int(cfg.get('background_samples', 48))
        if count < 3 or len(refs) < 3:
            raise ValueError('Background estimation needs at least three sample frames')
        picks = np.linspace(0, len(refs) - 1, min(count, len(refs))).astype(int)
        frames = []
        for position in picks:
            gray, allowed, _ = scene(reader.read(refs[position]), cfg)
            if frames and gray.shape != frames[0].shape:
                raise ValueError('Image dimensions changed within recording')
            normalized = gray.astype(np.float32)
            normalized -= np.median(normalized[allowed])
            frames.append(normalized)
        stack = np.stack(frames)
        self.background = np.median(stack, axis=0)
        self.noise = 1.4826 * np.median(np.abs(stack - self.background), axis=0)
        self.sample_indices = [int(refs[i]['index']) for i in picks]
        self.summary = {
            'method': 'recording-local temporal median; per-frame median exposure correction',
            'sample_indices': self.sample_indices,
            'uses_future_frames': True,
            'static_camera_assumed': True,
            'unstable_background_fraction': float(np.mean(self.noise[allowed] > cfg.get('difference_minimum', 8))),
        }
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_index = None
        self.missed = 0

    def geometry(self, image, index):
        from thermal_gait.data.prepare import letterbox
        cfg = self.cfg
        gray, allowed, scale = scene(image, cfg)
        if gray.shape != self.background.shape:
            raise ValueError('Image dimensions changed within recording')
        # A source gap is not a tracked transition. Seeking must replay the prefix.
        if self.previous_index is not None and index != self.previous_index + 1:
            self.reset()
        self.previous_index = index
        offset = float(np.median(gray.astype(np.float32)[allowed] - self.background[allowed]))
        reference = self.background + offset
        difference = np.abs(gray.astype(np.float32) - reference)
        threshold = np.maximum(float(cfg.get('difference_minimum', 8)),
                               float(cfg.get('background_noise_multiplier', 4)) * self.noise)
        binary = ((difference > threshold) & allowed).astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary[~allowed] = 0
        foreground_fraction = float(binary.sum() / allowed.sum())
        visual_signal = bool(np.ptp(gray[allowed]) > 0)
        candidates = []
        reason = 'no_foreground'
        if not visual_signal:
            reason = 'flat_frame'
        elif foreground_fraction > cfg.get('max_changed_fraction', .30):
            reason = 'widespread_change'
        else:
            n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
            for i in range(1, n):
                x, y, w, h, area = map(int, stats[i])
                if (cfg.get('component_min_area', .001) <= area / gray.size <= cfg.get('component_max_area', .20)
                        and h >= cfg.get('component_min_height_fraction', .08) * gray.shape[0]
                        and h >= cfg.get('component_min_height_width_ratio', .75) * w):
                    candidates.append({'label': i, 'area': area, 'height': h,
                                       'center': centroids[i], 'box': (x, y, x+w, y+h)})
            if not candidates and binary.any():
                reason = 'no_plausible_component'
        selected = None
        if candidates:
            if self.previous is None:
                ordered = sorted(candidates, key=lambda c: (-c['area'], c['label']))
                if len(ordered) > 1 and ordered[0]['area'] < cfg.get('initial_area_ratio', 1.5) * ordered[1]['area']:
                    reason = 'ambiguous_initial_target'
                else:
                    selected = ordered[0]
            else:
                gate = max(cfg.get('track_max_step_fraction', .08) * gray.shape[1],
                           .5 * self.previous['height']) * (self.missed + 1)
                ranked = []
                for c in candidates:
                    distance = float(np.linalg.norm(c['center'] - self.previous['center']))
                    ratio = c['area'] / self.previous['area']
                    if distance <= gate and 1 / cfg.get('track_max_area_ratio', 3) <= ratio <= cfg.get('track_max_area_ratio', 3):
                        score = distance / gate + .25 * abs(np.log(ratio))
                        ranked.append((score, c['label'], c))
                ranked.sort(key=lambda r: (r[0], r[1]))
                if not ranked:
                    reason = 'track_jump'
                elif len(ranked) > 1 and ranked[1][0] - ranked[0][0] < cfg.get('track_ambiguity_margin', .15):
                    reason = 'ambiguous_track'
                else:
                    selected = ranked[0][2]
        mask = np.zeros_like(gray, dtype=bool)
        centroid, body_height, box = None, None, None
        if selected is not None:
            candidate_mask = binary_fill_holes(labels == selected['label']) & allowed
            if candidate_mask.sum() / gray.size > cfg.get('component_max_area', .20):
                selected = None
                reason = 'filled_component_too_large'
            else:
                mask = candidate_mask
                ys, xs = np.where(mask)
                box = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
                centroid = (np.array([xs.mean(), ys.mean()]) + .5) * scale - .5
                body_height = float((box[3] - box[1]) * scale[1])
                reason = 'tracked_foreground' if self.previous is not None else 'initialized_foreground'
                self.previous, self.missed = selected, 0
        if selected is None:
            self.missed += 1
            if self.missed >= cfg.get('track_reset_after', 4):
                self.previous = None
        silhouette = np.zeros(cfg.get('silhouette_size', [64, 44]), dtype=np.uint8)
        if box:
            x0, y0, x1, y1 = box
            silhouette = letterbox((mask[y0:y1, x0:x1] * 255).astype(np.uint8),
                                   cfg.get('silhouette_size', [64, 44]), nearest=True)
        reference = np.clip(reference, 0, 255).astype(np.uint8)
        reference[~allowed] = gray[~allowed]
        difference[~allowed] = 0
        return dict(gray=gray, allowed=allowed, scale=scale, mask=mask, silhouette=silhouette,
                    centroid=centroid, height=body_height, mask_valid=bool(mask.any()),
                    visual_signal=visual_signal, background=int(np.median(gray[allowed])),
                    background_image=reference, difference=np.clip(difference, 0, 255).astype(np.uint8),
                    quality_flag=reason, candidate_count=len(candidates),
                    changed_fraction=foreground_fraction, exposure_offset=offset,
                    background_estimation=self.summary)


class TemporalSequence:
    """Lazy sequential replay makes random explorer seeks match batch preparation.

    Only background statistics and the last geometry stay in memory. Backward
    seeks replay from the start; no full raw-frame or ZIP-content cache is made.
    """
    def __init__(self, reader, refs, cfg):
        if any(b['index'] <= a['index'] for a, b in zip(refs, refs[1:])):
            raise ValueError('Temporal preprocessing requires increasing frame indices')
        self.reader, self.refs = reader, refs
        self.tracker = BackgroundTracker(reader, refs, cfg)
        self.position, self.last = -1, None

    def at(self, position):
        if not 0 <= position < len(self.refs):
            raise ValueError('Frame outside recording')
        if position < self.position:
            self.tracker.reset()
            self.position, self.last = -1, None
        while self.position < position:
            self.position += 1
            ref = self.refs[self.position]
            self.last = self.tracker.geometry(self.reader.read(ref), ref['index'])
        return self.last
