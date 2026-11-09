"""Train a scalar speed centroid classifier on training recordings only.

Consumes E17 measurements; no neural network and no m/s or calibrated
probabilities are claimed. Bag classification excludes fast in every split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import _bootstrap  # noqa: F401
from thermal_gait.data.splits import validate_splits
from thermal_gait.training.conditions import TARGETS, CLASS_NAMES, classification_metrics, fit_centroids, centroid_probabilities
from thermal_gait.utils import atomic_json, file_hash


def classify(measurements_path, manifest_path, out, task, feature):
    rows = json.loads(measurements_path.read_text())
    expected = json.loads(manifest_path.read_text())['recordings']
    validate_splits(expected)
    validate_splits(rows)
    indexed = {r['sequence_id']: r for r in expected}
    if len(indexed) != len(expected) or len(rows) != len(indexed) or {r['sequence_id'] for r in rows} != set(indexed):
        raise ValueError('Measurements and prepared cohort differ')
    for row in rows:
        source = indexed[row['sequence_id']]
        if any(row.get(k) != source.get(k) for k in ('person_id', 'source_recording_id', 'split', 'condition', 'environment', 'content_fingerprint')):
            raise ValueError('Measurement provenance differs from prepared cohort')
        if row.get(feature) is None or not np.isfinite(row[feature]):
            raise ValueError('Missing/nonfinite measurement; do not silently reduce the cohort')
    selected = [r for r in rows if task != 'bag_classification' or r['condition'] in {'normal', 'bag'}]
    subsets = {split: [r for r in selected if r['split'] == split] for split in ('train', 'val', 'test')}
    for split, subset in subsets.items():
        if {TARGETS[task][r['condition']] for r in subset} != set(CLASS_NAMES[task].values()):
            raise ValueError(f'Missing class in {split}')
    features = {s: np.array([[r[feature]] for r in subset]) for s, subset in subsets.items()}
    # Standardize using training statistics only (important for comparable score scale).
    mean, scale = features['train'].mean(0), features['train'].std(0)
    scale = np.where(scale > 1e-12, scale, 1)
    features = {s: (x - mean) / scale for s, x in features.items()}
    centers = fit_centroids(features['train'], subsets['train'], task)
    results = {s: classification_metrics(centroid_probabilities(features[s], centers), subsets[s], task)
               for s in ('val', 'test')}
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'metrics.json', results)
    atomic_json(out / 'provenance.json', {
        'source_sha256': file_hash(Path(__file__)),
        'task': task, 'feature': feature, 'fit_split': 'train', 'classifier': 'nearest class centroid',
        'measurements_sha256': file_hash(measurements_path), 'manifest_sha256': file_hash(manifest_path),
        'mean': mean.tolist(), 'scale': scale.tolist(), 'centroids': centers.tolist(),
        'probabilities_calibrated': False, 'units': 'pixels/frame' if feature == 'image_px_per_frame' else 'projected body heights/frame',
        'included_conditions': ['normal', 'bag'] if task == 'bag_classification' else ['normal', 'bag', 'fast']})
    print(out / 'metrics.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', choices=TARGETS, default='condition_classification')
    parser.add_argument('--feature', choices=['body_heights_per_frame', 'image_px_per_frame',
                                            'camera_corrected_body_heights_per_frame'], default='body_heights_per_frame')
    args = parser.parse_args()
    classify(args.measurements, args.manifest, args.out, args.task, args.feature)


if __name__ == '__main__':
    main()
