"""Extend the saved EJUST classification study. Run from the experiment checkout."""
import argparse
from collections import defaultdict
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path.cwd() / 'scripts'))
import indoor_cv as indoor
from outdoor_training import augmented_rows
from thermal_gait.data.splits import coverage
from thermal_gait.training.conditions import TARGETS, classification_metrics
from thermal_gait.utils import atomic_json, file_hash, load_config

ARMS = ('retain_v3', 'background_v4', 'plus_outdoor')


def read(path):
    return json.loads(path.read_text())


def preserve(path, content):
    if path.exists():
        if read(path) != content:
            raise ValueError(f'Saved content differs: {path}')
    else:
        atomic_json(path, content)


def same_thermal_inputs(left, right, left_cache, right_cache):
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        for key in ('sequence_id', 'person_id', 'condition', 'split', 'frame_indices', 'visual_signal_indices'):
            if a[key] != b[key]:
                return False
        path_a, path_b = left_cache / a['cache_path'], right_cache / b['cache_path']
        with np.load(path_a) as x, np.load(path_b) as y:
            if not np.array_equal(x['thermal'], y['thermal']):
                return False
    return True


def metrics(predictions, cohort, task):
    ids = [p['sequence_id'] for p in predictions]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(cohort):
        raise ValueError('Invalid or repeated test predictions')
    return classification_metrics([p['probabilities'] for p in predictions],
                                  [cohort[i] for i in ids], task)['overall']


def measure_cache(cache, manifest, indoor_root, inventory, data_root, out):
    dest = out / 'mixed_geometry.json'
    saved_indoor = read(indoor_root / 'background_v4' / 'geometry.json')
    references = {r['sequence_id']: r for r in read(inventory)['recordings']}
    cfg = read(cache / 'preprocessing.json')['config']
    provenance = {'inventory_sha256': file_hash(inventory),
                  'cache_manifest_sha256': file_hash(cache / 'split_manifest.json'),
                  'indoor_geometry_sha256': file_hash(indoor_root / 'background_v4' / 'geometry.json'),
                  'driver_sha256': file_hash(Path(__file__))}
    if dest.exists():
        saved = read(dest)
        if saved['provenance'] != provenance:
            raise ValueError('Mixed geometry inputs changed')
        return saved['measurements']
    measurements = {}
    with indoor.FrameReader(data_root) as reader:
        for row in manifest['recordings']:
            sequence = row['sequence_id']
            ref = references[sequence]
            if ref['content_fingerprint'] != row['content_fingerprint']:
                raise ValueError(f'Different raw recording: {sequence}')
            if sequence in saved_indoor:
                measurements[sequence] = saved_indoor[sequence]
            else:
                if file_hash(cache / row['cache_path']) != row['cache_sha256']:
                    raise ValueError(f'Different cache recording: {sequence}')
                measurements[sequence] = indoor.measure(reader, ref['frames'], cfg, row, cache)
    atomic_json(dest, {'provenance': provenance, 'measurements': measurements})
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('plan', 'smoke', 'full'), default='plan')
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--mixed-cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--models', nargs='+', help='IDs from configs/conditions, or speed. Defaults to all.')
    parser.add_argument('--inventory', type=Path, help='Full dataset inventory for the speed feature')
    parser.add_argument('--data-root', type=Path, default=os.environ.get('DATA_ROOT'))
    args = parser.parse_args()

    root, mixed_cache, out = (p.resolve() for p in (args.study_root, args.mixed_cache, args.out))
    if any(out == source or source in out.parents or out in source.parents
           for source in (root, mixed_cache, root.with_name(root.name + '_plus_outdoor'))):
        parser.error('Choose a separate output root')
    os.environ.setdefault('RUNS_ROOT', str(out))
    os.environ.setdefault('CACHE_ROOT', str(mixed_cache))
    models = {p.stem: load_config(p) for p in sorted(Path('configs/conditions').glob('C*.yaml'))}
    requested = set(args.models or [*models, 'speed'])
    if not models or requested - {*models, 'speed'}:
        parser.error('Run from the experiment checkout and use known model IDs')
    available = read(root / 'pooled_metrics.json')
    outdoor_history = root.with_name(root.name + '_plus_outdoor')
    paired_path = outdoor_history / 'paired_metrics.json'
    paired_available = read(paired_path) if paired_path.exists() else {}
    mixed_manifest_path = mixed_cache / 'split_manifest.json'
    mixed = read(mixed_manifest_path)
    if read(mixed_cache / 'preprocessing.json')['config']['mode'] != 'background_v4':
        raise ValueError('Expected a mixed background_v4 cache')
    cache = {arm: root / arm / 'cache' for arm in ARMS[:2]}
    cache['plus_outdoor'] = mixed_cache
    manifests, jobs = {}, []
    skips = defaultdict(int)
    for fold in range(1, 5):
        originals = {arm: root / arm / f'fold_{fold}' / 'manifest.json' for arm in ARMS[:2]}
        data = {arm: read(path) for arm, path in originals.items()}
        thermal_equal = ('retain_v3' in args.arms and
                         any(models[m]['data']['representation'] == 'thermal' for m in requested & models.keys())
                         and same_thermal_inputs(
            data['retain_v3']['recordings'], data['background_v4']['recordings'],
            cache['retain_v3'], cache['background_v4']))
        if 'plus_outdoor' in args.arms:
            rows = augmented_rows(data['background_v4']['recordings'], mixed['recordings'])
            data['plus_outdoor'] = dict(mixed, recordings=rows, coverage=coverage(rows),
                                       protocol='indoor_cv_plus_outdoor_training', outer_fold=fold)
        for arm in args.arms:
            folder = out / arm / f'fold_{fold}'
            manifest = originals.get(arm, folder / 'manifest.json')
            if arm == 'plus_outdoor':
                manifests[manifest] = data[arm]
            for task in indoor.TASKS:
                for model, base in models.items():
                    if model not in requested:
                        continue
                    old_key = f'{arm}/{task}/{model}'
                    historical = (f'{task}/{model}' in paired_available if arm == 'plus_outdoor'
                                  else old_key in available)
                    if historical:
                        skips['already evaluated'] += 1
                        continue
                    if arm == 'retain_v3' and thermal_equal and base['data']['representation'] == 'thermal':
                        skips['identical thermal input'] += 1
                        continue
                    cfg = copy.deepcopy(base)
                    cfg.update(task=task, runs_root=str(folder / task))
                    cfg['data'].update(cache_root=str(cache[arm]), manifest=str(manifest),
                                       include_conditions=list(TARGETS[task]))
                    jobs.append((arm, fold, task, model, folder / task, cfg, data[arm]['recordings']))
    print('New neural jobs:', {arm: sum(j[0] == arm for j in jobs) for arm in args.arms},
          '| skipped folds:', dict(skips), flush=True)

    do_speed = 'plus_outdoor' in args.arms and 'speed' in requested
    pilot_speed = do_speed and file_hash(mixed_manifest_path) == (
        'f4f9ace598ce157a7d176a2e52fde9e9ba9fd70cec651cda0ddf3500ff9ea499')
    if do_speed:
        print(f'Measured-speed evaluations: 8 outer folds; exact pilot cohort available: {pilot_speed}', flush=True)
    if args.stage == 'plan':
        return 0
    for path, manifest in manifests.items():
        preserve(path, manifest)
    failures, pooled, cohorts = {}, defaultdict(list), defaultdict(dict)
    prior_failures = out / 'failures.json'
    if prior_failures.exists():
        failures.update(read(prior_failures))
    for arm, fold, task, model, folder, cfg, rows in jobs:
        name = f'{arm}/fold_{fold}/{task}/{model}'
        failures.pop(name, None)
        key = f'{arm}/{task}/{model}'
        path = folder / f'{model}.yaml'
        config_text = yaml.safe_dump(cfg)
        folder.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text() != config_text:
            raise ValueError(f'Saved config differs: {path}')
        path.write_text(config_text)
        command = [sys.executable, 'scripts/run_experiment.py', '--config', str(path), '--resume']
        print(name, flush=True)
        for stage in (('smoke',) if args.stage == 'smoke' else ('smoke', 'full')):
            result = subprocess.run(command + (['--smoke'] if stage == 'smoke' else []))
            if result.returncode:
                failures[name] = {'stage': stage, 'exit_code': result.returncode}
                atomic_json(out / 'failures.json', failures)
                break
        else:
            if args.stage == 'full':
                predictions = read(folder / f'{model}_seed{cfg["seed"]}' / 'full' / 'test_predictions.json')
                test = {r['sequence_id']: r for r in rows if r['split'] == 'test' and r['condition'] in TARGETS[task]}
                metrics(predictions, test, task)
                pooled[key].append(predictions)
                cohorts[key].update(test)

    if args.stage == 'full' and do_speed:
        failures.pop('speed', None)
        if args.inventory is None or args.data_root is None:
            failures['speed'] = {'reason': 'Pass --inventory and --data-root to replay outdoor speed measurements'}
        else:
            try:
                measurements = measure_cache(mixed_cache, mixed, root, args.inventory, args.data_root, out)
                for manifest in manifests.values():
                    rows = manifest['recordings']
                    fold = manifest['outer_fold']
                    for task in indoor.TASKS:
                        test = {r['sequence_id']: r for r in rows if r['split'] == 'test' and r['condition'] in TARGETS[task]}
                        predictions = indoor.speed_predictions(rows, task, measurements)
                        key = f'plus_outdoor/{task}/speed'
                        metrics(predictions, test, task)
                        atomic_json(out / 'plus_outdoor' / f'fold_{fold}' / task / 'speed.json', predictions)
                        pooled[key].append(predictions)
                        cohorts[key].update(test)
                if pilot_speed:
                    task = 'condition_classification'
                    rows = mixed['recordings']
                    test = {r['sequence_id']: r for r in rows if r['split'] == 'test'}
                    predictions = indoor.speed_predictions(rows, task, measurements)
                    atomic_json(out / 'pilot_speed.json', {
                        'overall': metrics(predictions, test, task), 'test_total': len(test),
                        'predictions': predictions, 'manifest_sha256': file_hash(mixed_manifest_path)})
            except (ValueError, OSError) as error:
                failures['speed'] = {'reason': str(error)}

    if args.stage == 'full':
        summary_path = out / 'pooled_new_metrics.json'
        summary = read(summary_path) if summary_path.exists() else {}
        for key, predictions in pooled.items():
            arm, task, model = key.split('/')
            if len(predictions) != 4:
                continue
            combined = [p for fold in predictions for p in fold]
            summary[key] = {'overall': metrics(combined, cohorts[key], task), 'test_total': len(cohorts[key])}
            if arm != 'plus_outdoor':
                continue
            original_key = f'background_v4/{task}/{model}'
            failures.pop(key, None)
            baseline = pooled.get(original_key, [])
            if not baseline and model != 'speed':
                seed = models[model]['seed']
                paths = [out / 'background_v4' / f'fold_{fold}' / task / f'{model}_seed{seed}' /
                         'full' / 'test_predictions.json' for fold in range(1, 5)]
                if all(p.exists() and read(p.with_name('status.json'))['status'] == 'completed' for p in paths):
                    baseline = [read(p) for p in paths]
            if model == 'speed':
                baseline = [read(root / 'background_v4' / f'fold_{fold}' / task / 'speed.json')
                            for fold in range(1, 5)]
            if len(baseline) == 4:
                old = [p for fold in baseline for p in fold]
                if {p['sequence_id'] for p in combined} != {p['sequence_id'] for p in old}:
                    failures[key] = {'reason': 'Indoor and augmented predictions cover different test recordings'}
                    continue
                summary[key]['indoor_reference'] = metrics(old, cohorts[key], task)
                summary[key]['macro_f1_difference'] = (summary[key]['overall']['macro_f1'] -
                                                       summary[key]['indoor_reference']['macro_f1'])
        atomic_json(summary_path, summary)
        print(summary_path, flush=True)
    atomic_json(out / 'failures.json', failures)
    print(f'{len(failures)} failed or blocked comparisons. See {out / "failures.json"}', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
