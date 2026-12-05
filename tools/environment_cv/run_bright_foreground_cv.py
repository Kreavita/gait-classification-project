"""Run the original bright-foreground detector on the saved indoor CV folds."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from run_environment_cv import indoor, read, save_manifest, score, validate_model_cohort
from thermal_gait.data.audit import FrameReader
from thermal_gait.data.prepare import foreground_geometry, prepare, valid_starts
from thermal_gait.data.splits import coverage, validate_splits
from thermal_gait.training.conditions import TARGETS
from thermal_gait.utils import atomic_json, file_hash, load_config


MODE = 'foreground_v2'
REFERENCES = ('retain_v3', 'background_v4')


def measure_masks(data_root, inventory, detector, clip_length, prepared_rows):
    measurements = {}
    with FrameReader(data_root) as reader:
        for row in inventory:
            indices, areas, boxes = [], [], []
            decisions = Counter()
            sequence = row['sequence_id']
            for ref in row['frames']:
                found = foreground_geometry(reader.read(ref), detector)
                decisions[found['quality_flag'] or 'accepted'] += 1
                if found['mask_valid']:
                    indices.append(ref['index'])
                    mask = found['mask']
                    x0, y0, x1, y1 = found['box']
                    areas.append(float(np.count_nonzero(mask) / mask.size))
                    boxes.append(float((x1-x0) * (y1-y0) / mask.size))
            starts = len(valid_starts(indices, clip_length))
            if sequence in prepared_rows and indices != prepared_rows[sequence]['frame_indices']:
                raise ValueError(f'Detector replay differs from preparation: {sequence}')
            if bool(starts) != (sequence in prepared_rows):
                raise ValueError(f'Legacy preparation changed clip eligibility: {sequence}')
            measurements[sequence] = {
                'frames': len(row['frames']), 'detected': len(indices), 'valid_windows': starts,
                'condition': row['condition'], 'decisions': dict(decisions),
                'mask': indoor.variation(areas, indices), 'box': indoor.variation(boxes, indices),
            }
    return measurements


def reference_predictions(study, extension, recipe, fold, task, model, predicted, seed):
    job = Path(recipe) / f'fold_{fold}' / task / f'{model}_seed{seed}' / 'full'
    paths = [root / job / 'test_predictions.json' for root in (study, extension)]
    available = [path for path in paths if path.is_file()]
    if len(available) != 1:
        raise ValueError(f'Expected one saved reference prediction file: {job}')
    entries = {p['sequence_id']: p for p in read(available[0])}
    return [entries[p['sequence_id']] for p in predicted]


def fit_plan(args, manifest, available, configs):
    for fold in range(1, 5):
        reference_path = args.study_root / 'background_v4' / f'fold_{fold}' / 'manifest.json'
        reference = read(reference_path)['recordings']
        if any(r['environment'] != 'indoor' for r in reference):
            raise ValueError('Reference fold contains a non-indoor recording')
        splits = {r['sequence_id']: r for r in reference}
        if not available.keys() <= splits.keys():
            raise ValueError('Bright-foreground crop includes a walk absent from the original folds')
        rows = []
        for k, r in available.items():
            other = splits[k]
            for field in ('person_id', 'condition', 'source_recording_id', 'content_fingerprint'):
                if r[field] != other[field]:
                    raise ValueError(f'Reference walk differs in {field}: {k}')
            rows.append(dict(r, split=other['split']))
        validate_splits(rows)
        folder = args.out / MODE / f'fold_{fold}'
        output_path = folder / 'manifest.json'
        save_manifest(output_path, dict(manifest, recordings=rows, coverage=coverage(rows),
                                       protocol='indoor_bright_foreground_cv', outer_fold=fold,
                                       reference_sha256=file_hash(reference_path), split_fractions=[.5,.25,.25]))
        for task in indoor.TASKS:
            for model, root_cfg in configs.items():
                cfg = load_config(root_cfg)
                job = folder / task
                cfg.update(task=task, runs_root=str(job))
                cfg['data'].update(cache_root=str(args.out/'cache'), manifest=str(output_path),
                                   include_conditions=list(TARGETS[task]))
                test = validate_model_cohort(rows, cfg)
                job.mkdir(parents=True, exist_ok=True)
                config_path = job / (model + '.yaml')
                text = yaml.safe_dump(cfg)
                if not config_path.exists():
                    config_path.write_text(text)
                if config_path.read_text() != text:
                    raise ValueError(f'Existing configuration differs: {config_path}')
                yield fold, task, model, cfg['seed'], test, config_path


def run(args):
    data = load_config('configs/data_conditions.yaml')
    data.update(inventory=str(args.study_root/'indoor_inventory.json'), cache_root=str(args.out/'cache'))
    data['preprocessing']['mode'] = MODE
    inventory = read(Path(data['inventory']))['recordings']
    if any(r['environment'] != 'indoor' or r['representation'] != 'gray' for r in inventory):
        raise ValueError('Expected the saved indoor grayscale inventory')
    manifest = prepare(data)
    available = {r['sequence_id']: r for r in manifest['recordings']}
    geometry_path = args.out/'geometry.json'
    if not geometry_path.exists():
        atomic_json(geometry_path, measure_masks(data['data_root'], inventory, data['preprocessing'],
                                                data['minimum_clip_length'], available))
    configs = {p.stem: p for p in sorted(Path('configs/conditions').glob('C*.yaml'))
               if load_config(p)['data']['representation'] == 'silhouette'}
    if len(configs) != 6:
        raise ValueError('Expected the six existing silhouette configurations')
    plan = list(fit_plan(args, manifest, available, configs))
    print(f'{len(available)} of {len(inventory)} indoor recordings have a valid mask clip. {len(plan)} model jobs.', flush=True)
    failures, predictions = {}, defaultdict(dict)
    for fold, task, model, seed, test, config_path in plan:
        job = f'{MODE}/fold_{fold}/{task}/{model}'
        cmd = [sys.executable, 'scripts/run_experiment.py', '--config', str(config_path), '--resume']
        phases = ('smoke',) if args.stage == 'smoke' else ('smoke', 'full')
        for phase in phases:
            code = subprocess.run(cmd + (['--smoke'] if phase == 'smoke' else [])).returncode
            if code:
                failures[job] = {'phase': phase, 'exit_code': code}
                atomic_json(args.out/'failures.json', failures)
                break
        else:
            if args.stage == 'full':
                path = config_path.parent / f'{model}_seed{seed}' / 'full' / 'test_predictions.json'
                bright = read(path)
                group = {MODE: bright}
                for recipe in REFERENCES:
                    group[recipe] = reference_predictions(args.study_root, args.extension_root,
                                                          recipe, fold, task, model, bright, seed)
                predictions[task, model][fold] = test, group
    if args.stage == 'full':
        pooled = {}
        for (task, model), folds in predictions.items():
            if len(folds) != 4:
                continue
            test, combined = {}, defaultdict(list)
            for rows, groups in folds.values():
                if test.keys() & rows.keys():
                    raise ValueError(f'Repeated held-out recording: {task}/{model}')
                test.update(rows)
                for recipe, entries in groups.items():
                    combined[recipe].extend(entries)
            pooled[f'{task}/{model}'] = {mode: score(test, entries, task)['overall']
                                        for mode, entries in combined.items()}
        atomic_json(args.out/'pooled_metrics.json', pooled)
    atomic_json(args.out/'failures.json', failures)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', required=True, type=Path)
    parser.add_argument('--extension-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--stage', choices=('smoke', 'full'), default='full')
    args = parser.parse_args()
    args.study_root, args.extension_root, args.out = (p.resolve() for p in
                                                     (args.study_root, args.extension_root, args.out))
    if any(args.out == root or args.out in root.parents or root in args.out.parents
           for root in (args.study_root, args.extension_root)):
        parser.error('Use a separate output root')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
