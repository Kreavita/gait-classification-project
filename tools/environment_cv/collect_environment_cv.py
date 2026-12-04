"""Verify a finished environment CV run and export aggregate audit evidence."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median

from run_environment_cv import ARMS, read, score, validate_model_cohort
from thermal_gait.data.splits import validate_splits
from thermal_gait.training.conditions import TARGETS
from thermal_gait.utils import file_hash, load_config


def fold_manifests(root):
    manifests, counts = {}, {}
    for fold in range(1, 5):
        outside = {}
        for arm in ARMS:
            path = root / arm / f'fold_{fold}' / 'manifest.json'
            rows = read(path)['recordings']
            validate_splits(rows)
            manifests[arm, fold] = path, rows
            outside[arm] = {row['sequence_id']: row for row in rows if row['environment'] == 'outdoor'}
            for split in ('train', 'val', 'test'):
                for setting in ('indoor', 'outdoor'):
                    group = [r for r in rows if r['split'] == split and r['environment'] == setting]
                    if group:
                        counts[f'{arm}/{fold}/{setting}/{split}'] = {
                            'participants': len({r['person_id'] for r in group}),
                            'conditions': dict(Counter(r['condition'] for r in group)),
                        }
        if outside['mixed'] != outside['outdoor_only']:
            raise ValueError(f'Outdoor assignments differ across regimes for fold {fold}')
    return manifests, counts


def checked_fold(root, arm, fold, task, model, path, rows, timers):
    folder = root / arm / f'fold_{fold}' / task
    if model == 'speed':
        predictions = read(folder / 'speed.json')
        eligible = {r['sequence_id']: r for r in rows
                    if r['split'] == 'test' and r['condition'] in TARGETS[task]}
        test = {p['sequence_id']: eligible[p['sequence_id']] for p in predictions}
    else:
        cfg = load_config(folder / f'{model}.yaml')
        run = folder / f'{model}_seed{cfg["seed"]}'
        test = validate_model_cohort(rows, cfg)
        predictions = read(run / 'full/test_predictions.json')
        for phase, expected in (('smoke', 'ready'), ('full', 'completed')):
            status = read(run / phase / 'status.json')
            if status['status'] != expected or status['manifest_sha256'] != file_hash(path):
                raise ValueError(f'Unverified {phase} run: {run}')
            elapsed = status['wall_seconds']
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f'Invalid {phase} timer: {run}')
            timers[phase, arm, model].append(elapsed)
    metrics = score(test, predictions, task)
    return test, predictions, {'overall': metrics['overall'], 'by_environment': metrics['by_environment']}


def timer_summary(values):
    return {'runs': len(values), 'seconds': sum(values), 'median_seconds': median(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Completed Coder environment CV output directory')
    args = parser.parse_args()
    root = args.root.resolve()
    exit_file = root / 'batch_exit_code'
    metrics_path = root / 'pooled_metrics.json'
    pooled = read(metrics_path)
    if exit_file.read_text().strip() != '0' or read(root / 'failures.json'):
        raise ValueError('Expected a completed batch with no failures')
    models = {p.stem for p in Path('configs/conditions').glob('C*.yaml')} | {'speed'}
    expected = {f'{arm}/{task}/{model}' for arm in ARMS for task in TARGETS if task != 'bag_classification'
                for model in models}
    if set(pooled) != expected:
        raise ValueError('Missing or unexpected pooled result keys')
    manifests, counts = fold_manifests(root)
    timers, fold_metrics, cohorts = defaultdict(list), {}, {}
    for key, saved in sorted(pooled.items()):
        arm, task, model = key.split('/')
        test, predictions = {}, []
        for fold in range(1, 5):
            path, rows = manifests[arm, fold]
            held_out, entries, metrics = checked_fold(root, arm, fold, task, model, path, rows, timers)
            if test.keys() & held_out.keys():
                raise ValueError(f'Repeated recording in outer test folds: {key}')
            test.update(held_out)
            predictions.extend(entries)
            fold_metrics[f'{key}/{fold}'] = metrics
            cohorts[arm, task, model, fold] = {r['sequence_id'] for r in held_out.values() if r['environment'] == 'outdoor'}
        if score(test, predictions, task) != saved:
            raise ValueError(f'Recomputed scores differ from the Coder result: {key}')
    for (arm, task, model, fold), ids in cohorts.items():
        if arm == 'mixed' and ids != cohorts['outdoor_only', task, model, fold]:
            raise ValueError(f'Outdoor test recordings differ across regimes: {task}/{model}/{fold}')
    with (root / 'batch.log').open() as log:
        start = log.readline().strip()
    print(json.dumps({
        'launch_line': start,
        'completed_utc': datetime.fromtimestamp(exit_file.stat().st_mtime, timezone.utc).isoformat(timespec='seconds'),
        'pooled_metrics_sha256': file_hash(metrics_path),
        'manifest_counts': counts,
        'fold_metrics': fold_metrics,
        'matched_outdoor_model_task_folds': len(cohorts) // 2,
        'timers': {phase: timer_summary([t for (key, _, _), values in timers.items() if key == phase for t in values])
                   for phase in ('smoke', 'full')},
        'model_timers': {'/'.join(key): timer_summary(values) for key, values in sorted(timers.items())},
    }, indent=2))


if __name__ == '__main__':
    main()
