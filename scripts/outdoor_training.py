"""Paired outdoor-data augmentation of the saved indoor temporal-model folds."""
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from thermal_gait.data.splits import coverage, validate_splits
from thermal_gait.training.conditions import classification_metrics, TARGETS
from thermal_gait.utils import atomic_json


def read(path):
    return json.loads(path.read_text())


def augmented_rows(indoor, mixed):
    validate_splits(indoor)
    reference = {r['sequence_id']: r for r in indoor}
    if any(r['environment'] != 'indoor' for r in indoor):
        raise ValueError('Expected indoor reference fold')
    held_out = {r['person_id'] for r in indoor if r['split'] != 'train'}
    result = []
    for row in mixed:
        if row['environment'] == 'indoor':
            original = reference.pop(row['sequence_id'])
            for field in ('person_id', 'condition', 'source_recording_id', 'content_fingerprint',
                          'cache_sha256', 'frame_indices', 'visual_signal_indices'):
                if row[field] != original[field]:
                    raise ValueError(f'Indoor baseline differs in {field}')
            result.append(dict(row, split=original['split']))
        elif row['person_id'] not in held_out:
            result.append(dict(row, split='train'))
    if reference or len(result) == len(indoor):
        raise ValueError('Missing baseline recordings or no eligible outdoor recordings')
    validate_splits(result)
    return result


def paired_evaluation(indoor_root, smoke_only):
    cache_value = os.environ.get('MIXED_CACHE_ROOT') or os.environ.get('CACHE_ROOT')
    if not cache_value:
        raise ValueError('Set MIXED_CACHE_ROOT to the full indoor/outdoor background_v4 cache')
    cache = Path(cache_value).resolve()
    if read(cache/'preprocessing.json')['config']['mode'] != 'background_v4':
        raise ValueError('Expected the mixed background_v4 cache')
    mixed = read(cache/'split_manifest.json')
    out = Path(os.environ.get('OUTDOOR_CV_ROOT', str(indoor_root) + '_plus_outdoor')).resolve()
    jobs = []
    manifests = {}
    for fold in range(1, 5):
        baseline = indoor_root/'background_v4'/f'fold_{fold}'
        rows = augmented_rows(read(baseline/'manifest.json')['recordings'], mixed['recordings'])
        path = out/f'fold_{fold}'/'manifest.json'
        manifests[path] = dict(mixed, recordings=rows, coverage=coverage(rows),
                               protocol='indoor_cv_plus_outdoor_training', outer_fold=fold)
        for task in ('pace_classification', 'condition_classification'):
            for model in ('C12_resnet_xlstm', 'C13_resnet_transformer'):
                config = yaml.safe_load((baseline/task/(model + '.yaml')).read_text())
                run_name = f"{model}_seed{config['seed']}"
                original = read(baseline/task/run_name/'full'/'test_predictions.json')
                test = {r['sequence_id']: r for r in rows if r['split']=='test' and r['condition'] in TARGETS[task]}
                if {r['sequence_id'] for r in original} != set(test) or len(original) != len(test):
                    raise ValueError('Saved baseline predictions differ from the indoor test cohort')
                config.update(runs_root=str(path.parent/task))
                config['data'].update(manifest=str(path), cache_root=str(cache))
                jobs.append((path.parent/task/(model + '.yaml'), config, original, test, run_name))
    out.mkdir(parents=True, exist_ok=False)
    for path, manifest in manifests.items():
        atomic_json(path, manifest)
    for path, config, *_ in jobs:
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(config))
    paired = {}
    for smoke in ([True] if smoke_only else [True, False]):
        for path, config, original, test, run_name in jobs:
            subprocess.run([sys.executable, 'scripts/run_experiment.py', '--config', str(path)] +
                           (['--smoke'] if smoke else []), check=True)
            if smoke:
                continue
            new = read(path.parent/run_name/'full'/'test_predictions.json')
            index = {r['sequence_id']: r for r in new}
            if set(index) != set(test) or len(index) != len(new):
                raise ValueError('Mixed-arm predictions differ from the paired cohort')
            entries = paired.setdefault((config['task'], config['id']), [])
            for r in original:
                key = r['sequence_id']
                entries.append((test[key], r['probabilities'], index[key]['probabilities']))
    if paired:
        results = {}
        for (task, model), entries in paired.items():
            rows, old, new = zip(*entries)
            if len({r['sequence_id'] for r in rows}) != len(rows):
                raise ValueError('Repeated outer-test recording')
            before, after = [classification_metrics(p, rows, task)['overall'] for p in (old, new)]
            results[f'{task}/{model}'] = dict(indoor=before, plus_outdoor=after,
                                              macro_f1_difference=after['macro_f1']-before['macro_f1'])
        atomic_json(out/'paired_metrics.json', results)
        print(out/'paired_metrics.json')
