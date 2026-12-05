"""Fit the non-neural speed baseline on the archived bright-foreground indoor folds."""
import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from run_bright_foreground_cv import MODE, REFERENCES, indoor, read, score
from thermal_gait.data.audit import FrameReader
from thermal_gait.data.splits import validate_splits
from thermal_gait.evaluation.speed import foreground_geometry, selected_windows, trajectory_speed
from thermal_gait.training.conditions import TARGETS
from thermal_gait.utils import atomic_json, file_hash


def measure_recording(reader, source, prepared, detector, cache):
    sequence = prepared['sequence_id']
    if source['content_fingerprint'] != prepared['content_fingerprint']:
        raise ValueError(f'Raw recording differs from the prepared sequence: {sequence}')
    path = cache / prepared['cache_path']
    if file_hash(path) != prepared['cache_sha256']:
        raise ValueError(f'Cached recording changed: {sequence}')
    indices = prepared['frame_indices']
    windows = selected_windows(indices)
    refs = {ref['index']: ref for ref in source['frames']}
    with np.load(path) as arrays:
        if arrays['frame_indices'].tolist() != indices:
            raise ValueError(f'Cached frame indices changed: {sequence}')
        clips = arrays['silhouette']
    positions = {index: i for i, index in enumerate(indices)}
    found = {}
    for index in sorted({index for window in windows for index in window}):
        frame = foreground_geometry(reader.read(refs[index]), detector)
        if not np.array_equal(frame['silhouette'], clips[positions[index]]):
            raise ValueError(f'Replayed mask does not match the cached silhouette: {sequence}/{index}')
        found[index] = frame['centroid'], frame['height']
    speeds = []
    for window in windows:
        centroids, heights = zip(*(found[index] for index in window))
        speeds.append(trajectory_speed(window, centroids, heights))
    return {
        'condition': prepared['condition'],
        'windows': len(windows),
        'body_heights_per_frame': float(np.mean([s['body_heights_per_frame'] for s in speeds])),
        'image_px_per_frame': float(np.mean([s['image_px_per_frame'] for s in speeds])),
    }


def evaluate(study, bright, measurements):
    predictions = defaultdict(lambda: defaultdict(list))
    held_out = defaultdict(dict)
    for fold in range(1, 5):
        name = f'fold_{fold}'
        path = bright / MODE / name / 'manifest.json'
        manifest = read(path)
        if manifest['reference_sha256'] != file_hash(study / 'background_v4' / name / 'manifest.json'):
            raise ValueError(f'The indoor reference fold has changed: {name}')
        rows = manifest['recordings']
        validate_splits(rows)
        if any(row['environment'] != 'indoor' for row in rows):
            raise ValueError(f'Unexpected outdoor recording in {name}')
        for task in indoor.TASKS:
            test = {row['sequence_id']: row for row in rows
                    if row['split'] == 'test' and row['condition'] in TARGETS[task]}
            if set(held_out[task]) & set(test):
                raise ValueError(f'Repeated outer test recording in {name}/{task}')
            held_out[task].update(test)
            result = indoor.speed_predictions(rows, task, measurements)
            score(test, result, task)
            atomic_json(path.parent / task / 'speed.json', result)
            predictions[task][MODE].extend(result)
            for recipe in REFERENCES:
                reference = read(study / recipe / name / task / 'speed.json')
                predictions[task][recipe].extend(p for p in reference if p['sequence_id'] in test)
    return {f'{task}/speed': {recipe: score(held_out[task], entries, task)['overall']
                             for recipe, entries in by_recipe.items()}
            for task, by_recipe in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', required=True, type=Path)
    parser.add_argument('--bright-root', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, default=os.environ.get('DATA_ROOT'))
    args = parser.parse_args()
    if args.data_root is None:
        parser.error('Set DATA_ROOT or pass --data-root')
    study, bright = args.study_root.resolve(), args.bright_root.resolve()
    cache = bright / 'cache'
    recipe = read(cache / 'preprocessing.json')['config']
    if recipe['mode'] != MODE:
        raise ValueError('Expected the bright-foreground cache')
    sources = {r['sequence_id']: r for r in read(study / 'indoor_inventory.json')['recordings']}
    rows = read(bright / MODE / 'fold_1' / 'manifest.json')['recordings']
    with FrameReader(args.data_root) as reader:
        measurements = {r['sequence_id']: measure_recording(reader, sources[r['sequence_id']], r, recipe, cache)
                        for r in rows}
    pooled = evaluate(study, bright, measurements)
    atomic_json(bright / 'speed_measurements.json', measurements)
    atomic_json(bright / 'pooled_speed.json', pooled)
    print(f'Measured speed on {len(measurements)} indoor recordings; {bright / "pooled_speed.json"}')


if __name__ == '__main__':
    main()
