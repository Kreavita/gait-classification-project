"""Indoor, person-disjoint 4-fold evaluation. Run through run_indoor_cv.sh."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import yaml
import _bootstrap  # noqa: F401
from thermal_gait.data.audit import FrameReader
from thermal_gait.data.prepare import prepare, retained_geometry, representation_starts
from thermal_gait.data.temporal import TemporalSequence
from thermal_gait.data.splits import validate_splits, coverage
from thermal_gait.evaluation.speed import selected_windows, trajectory_speed
from thermal_gait.training.conditions import TARGETS, centroid_probabilities, classification_metrics, fit_centroids
from thermal_gait.utils import load_config, atomic_json, file_hash

TASKS = ('pace_classification', 'condition_classification')
MODELS = ('C02_gaitpart', 'C09_foundationgait', 'C12_resnet_xlstm', 'C13_resnet_transformer')


def fold_groups(rows):
    """Balance participant counts and class counts without using model outcomes."""
    counts = defaultdict(Counter)
    for r in rows:
        counts[r['person_id']][r['condition']] += 1
    people = sorted(counts)
    rng = random.Random(42)
    best, score = None, float('inf')
    for _ in range(500):
        rng.shuffle(people)
        groups = [people[i::4] for i in range(4)]
        totals = [sum((counts[p] for p in group), Counter()) for group in groups]
        if any(len(c) != 3 for c in totals):
            continue
        imbalance = sum(np.var([c[label] for c in totals]) for label in TARGETS[TASKS[1]])
        if imbalance < score:
            best, score = groups, imbalance
    if best is None:
        raise ValueError('Insufficient indoor coverage for four folds')
    return {person: i for i, group in enumerate(best) for person in group}


def variation(values, indices):
    if not values:
        return None
    x = np.asarray(values)
    median = np.median(x)
    adjacent = np.abs(np.diff(x))[np.diff(indices) == 1]
    return dict(median=float(median), relative_mad=float(np.median(abs(x - median)) / median),
                median_absolute_step=float(np.median(adjacent)) if adjacent.size else None)


def measure(reader, refs, cfg, row, cache):
    sequence = TemporalSequence(reader, refs, cfg) if cfg['mode'] == 'background_v4' else None
    indices, area, box, centers, heights = [], [], [], {}, {}
    with np.load(cache / row['cache_path']) as arrays:
        silhouettes = arrays['silhouette']
    for pos, ref in enumerate(refs):
        frame = sequence.at(pos) if sequence else retained_geometry(reader.read(ref), cfg)
        index = ref['index']
        if row['frame_indices'][pos] != index or not np.array_equal(frame['silhouette'], silhouettes[pos]):
            raise ValueError('Replayed geometry differs from the prepared sequence')
        y, x = np.where(frame['mask'])
        if x.size:
            indices.append(index)
            area.append(x.size / frame['mask'].size)
            box.append((int(np.ptp(x))+1) * (int(np.ptp(y))+1) / frame['mask'].size)
            centers[index], heights[index] = frame['centroid'], frame['height']
    starts = representation_starts(row, 'silhouette', 16)
    speeds = []
    if len(starts):
        for w in selected_windows(row['frame_indices'], starts=starts):
            speeds.append(trajectory_speed(w, [centers[i] for i in w], [heights[i] for i in w])['body_heights_per_frame'])
    return dict(frames=len(refs), detected=len(indices), mask=variation(area, indices),
                box=variation(box, indices), body_heights_per_frame=float(np.mean(speeds)) if speeds else None)


def speed_predictions(rows, task, measurements):
    subsets = {}
    for split in ('train', 'test'):
        subsets[split] = [r for r in rows if r['split'] == split and r['condition'] in TARGETS[task]
                          and measurements[r['sequence_id']]['body_heights_per_frame'] is not None]
        if {r['condition'] for r in subsets[split]} != set(TARGETS[task]):
            raise ValueError(f'Missing measurable {task} class in {split}')
    def features(subset):
        return np.array([[measurements[r['sequence_id']]['body_heights_per_frame']] for r in subset])
    train = features(subsets['train'])
    scale = train.std() or 1.
    centers = fit_centroids((train-train.mean())/scale, subsets['train'], task)
    probs = centroid_probabilities((features(subsets['test'])-train.mean())/scale, centers)
    return [{'sequence_id': r['sequence_id'], 'probabilities': p.tolist()} for r,p in zip(subsets['test'], probs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--add-outdoor', action='store_true',
                        help='Add outdoor training data to the saved indoor v4 temporal-model folds')
    args = parser.parse_args()
    if args.add_outdoor:
        from outdoor_training import paired_evaluation
        paired_evaluation(Path(os.environ['INDOOR_ROOT']), args.smoke_only)
        return
    inventory_path = Path(os.environ['MANIFEST_ROOT']) / 'inventory.json'
    inventory = json.loads(inventory_path.read_text())
    raw = {r['sequence_id']: r for r in inventory['recordings'] if r['environment']=='indoor' and r['representation']=='gray'}
    groups = fold_groups(raw.values())
    root = Path(os.environ['INDOOR_ROOT']).resolve()
    root.mkdir(parents=True, exist_ok=False)
    inventory_path_out = root/'indoor_inventory.json'
    atomic_json(inventory_path_out, {'recordings': list(raw.values()), 'training_blockers': inventory.get('training_blockers', []),
                                    'source_inventory_sha256': file_hash(inventory_path)})
    atomic_json(root/'person_folds.json', groups)
    predictions = defaultdict(list)
    jobs = []
    for version in ('retain_v3', 'background_v4'):
        cache = root/version/'cache'
        cfg = load_config('configs/data_conditions.yaml')
        cfg.update(cache_root=str(cache), inventory=str(inventory_path_out))
        cfg['preprocessing']['mode'] = version
        manifest = prepare(cfg)
        rows = manifest['recordings']
        with FrameReader(cfg['data_root']) as reader:
            measurements = {r['sequence_id']: measure(reader, raw[r['sequence_id']]['frames'], cfg['preprocessing'], r, cache) for r in rows}
        atomic_json(root/version/'geometry.json', measurements)
        for fold in range(4):
            folder = root/version/f'fold_{fold+1}'
            assigned = [dict(r, split=('test' if groups[r['person_id']]==fold else 'val'
                        if groups[r['person_id']]==(fold+1)%4 else 'train')) for r in rows]
            validate_splits(assigned)
            path = folder/'manifest.json'
            atomic_json(path, dict(manifest, recordings=assigned, coverage=coverage(assigned),
                                   split_fractions=[.5,.25,.25], protocol='indoor_person_cv', outer_fold=fold+1))
            for task in TASKS:
                subset = [r for r in assigned if r['condition'] in TARGETS[task]]
                validate_splits(subset)
                speed = speed_predictions(subset, task, measurements)
                atomic_json(folder/task/'speed.json', speed)
                predictions[version,task,'speed'].extend(speed)
                for model in MODELS:
                    conf = load_config(f'configs/conditions/{model}.yaml')
                    if version=='retain_v3' and conf['data']['representation']=='thermal':
                        continue
                    conf.update(task=task, runs_root=str(folder/task))
                    conf['data'].update(cache_root=str(cache), manifest=str(path), include_conditions=list(TARGETS[task]))
                    config_path = folder/task/(model + '.yaml')
                    config_path.write_text(yaml.safe_dump(conf))
                    jobs.append(((version, task, model), config_path, conf))
    for smoke in ([True] if args.smoke_only else [True, False]):
        for key, config_path, conf in jobs:
            command = [sys.executable, 'scripts/run_experiment.py', '--config', str(config_path)]
            subprocess.run(command + (['--smoke'] if smoke else []), check=True)
            directory = Path(conf['runs_root']) / f"{conf['id']}_seed{conf['seed']}" / 'full'
            if not smoke:
                predictions[key].extend(json.loads((directory/'test_predictions.json').read_text()))
    if not args.smoke_only:
        summary = {}
        for (version,task,model), entries in predictions.items():
            ids = [p['sequence_id'] for p in entries]
            if len(ids) != len(set(ids)):
                raise ValueError('Repeated outer-test recording')
            other = 'retain_v3' if version=='background_v4' else 'background_v4'
            matching = predictions.get((other,task,model), entries)
            common = {p['sequence_id'] for p in matching}
            def score(items):
                if not items:
                    return None
                return classification_metrics([p['probabilities'] for p in items],
                                              [raw[p['sequence_id']] for p in items], task)['overall']
            summary['/'.join((version,task,model))] = {
                'eligible': score(entries), 'matched': score([p for p in entries if p['sequence_id'] in common]),
                'by_outer_fold': {
                    str(fold + 1): score([p for p in entries if groups[raw[p['sequence_id']]['person_id']] == fold])
                    for fold in range(4)
                },
                'total_indoor_recordings': sum(r['condition'] in TARGETS[task] for r in raw.values())}
        atomic_json(root/'pooled_metrics.json', summary)
        print(root/'pooled_metrics.json')


if __name__ == '__main__':
    main()
