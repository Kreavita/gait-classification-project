import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from thermal_gait.data.dataset import ClipDataset
from thermal_gait.training import runner
from thermal_gait.training.conditions import (LABELS, TARGETS, CLASS_NAMES, ConditionBatchSampler,
    classification_loss, classification_metrics, fit_centroids, centroid_probabilities)
from thermal_gait.utils import atomic_json, file_hash, load_config


class TinyClassifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 8 * 8, 8), nn.Dropout(.2))
        self.classifier = nn.Linear(8, classes)
        self.provenance = {'name': 'synthetic_classifier'}

    def forward(self, x):
        features = self.head(x)
        return {'embedding': features, 'logits': self.classifier(features)}


@pytest.fixture
def condition_config(tmp_path, monkeypatch):
    root = tmp_path / 'cache'
    root.mkdir()
    rows = []
    rng = np.random.default_rng(43)
    for person in range(8):
        split = 'train' if person < 4 else 'val' if person < 6 else 'test'
        for condition in LABELS:
            name = f'p{person}_{condition}'
            path = root / (name + '.npz')
            images = rng.integers(0, 256, (8, 8, 8), dtype=np.uint8)
            np.savez_compressed(path, thermal=images, silhouette=images, frame_indices=np.arange(8))
            rows.append(dict(person_id=f'p{person}', sequence_id=name, source_recording_id=name,
                             content_fingerprint=name, condition=condition, environment='indoor', split=split,
                             recipe_hash='synthetic', cache_path=path.name, cache_sha256=file_hash(path),
                             frame_indices=list(range(8))))
    atomic_json(root / 'split_manifest.json', {'recipe_hash': 'synthetic', 'recordings': rows})
    cfg = load_config('configs/conditions/C12_resnet_xlstm.yaml')
    cfg.update(runs_root=str(tmp_path / 'runs'), device='cpu', id='test_conditions')
    cfg['data'].update(manifest=str(root / 'split_manifest.json'), cache_root=str(root),
                       clip_length=4, eval_clips=2, workers=0)
    cfg['training'].update(precision='fp32', epochs=2, steps_per_epoch=2, batch_size=3)
    monkeypatch.setattr(runner, 'build_model', lambda cfg, classes, *a, **k: TinyClassifier(classes))
    monkeypatch.setattr(runner, 'environment', lambda: {'cuda_available': False})
    return cfg


def test_condition_labels_are_not_person_labels(condition_config):
    subsets, _ = runner.read_data(condition_config)
    dataset = runner.dataset_for(subsets['train'], condition_config, labels=LABELS)
    for index, _ in enumerate(dataset.items):
        item = dataset[index]
        assert item['label'] == LABELS[dataset.rows[item['row_index']]['condition']]
    assert len({r['person_id'] for r in subsets['train']}) != len(LABELS)
    sampler = ConditionBatchSampler(subsets['train'], 3, 5, 42)
    assert list(sampler) == list(sampler)
    sampler.epoch = 1
    assert list(sampler) != list(ConditionBatchSampler(subsets['train'], 3, 5, 42))


def test_bag_protocol_excludes_fast_from_every_split(condition_config):
    cfg = condition_config
    cfg['task'] = 'bag_classification'
    cfg['data']['include_conditions'] = ['normal', 'bag']
    subsets, _ = runner.read_data(cfg)
    assert all({r['condition'] for r in rows} == {'normal', 'bag'} for rows in subsets.values())
    dataset = runner.dataset_for(subsets['test'], cfg, labels=TARGETS[cfg['task']])
    assert {dataset[i]['label'] for i in range(len(dataset))} == {0, 1}
    path = runner.run(cfg)
    assert json.loads((path / 'status.json').read_text())['status'] == 'completed'
    predictions = json.loads((path / 'test_predictions.json').read_text())
    assert all(r['condition'] != 'fast' and len(r['probabilities']) == 2 for r in predictions)


def test_recording_metrics_known_confusion_and_macro_f1():
    rows = [dict(condition=c, environment='indoor') for c in LABELS]
    result = classification_metrics(np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1]]), rows)
    assert result['overall']['confusion_matrix'] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]
    assert result['overall']['accuracy'] == pytest.approx(2 / 3)
    assert result['overall']['balanced_accuracy'] == pytest.approx(2 / 3)
    assert result['overall']['macro_f1'] == pytest.approx(5 / 9)


@pytest.mark.parametrize('classes', [2, 3])
def test_ce_needs_no_identity_pairs_and_matches_partwise_reference(classes):
    logits = torch.randn(3, classes, 4, requires_grad=True)
    labels = torch.arange(3) % classes
    loss, _ = classification_loss({'logits': logits}, labels, {'logit_scale': 2}, classes)
    expected = torch.stack([nn.functional.cross_entropy(part * 2, labels) for part in logits.unbind(2)]).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_classification_resume_matches_uninterrupted_and_saves_probabilities(condition_config, monkeypatch, tmp_path):
    cfg = condition_config
    reference = runner.run(cfg)
    assert json.loads((reference / 'status.json').read_text())['status'] == 'completed'
    expected = runner.load_checkpoint(reference / 'latest.pt')
    assert 'val_macro_f1' in expected['history'][0] and 'val_mAP' not in expected['history'][0]
    other = copy.deepcopy(cfg)
    other['id'] = 'resumed_conditions'
    save = runner.save_checkpoint

    def interrupt(path, state):
        save(path, state)
        if path.name == 'latest.pt' and state['next_epoch'] == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, 'save_checkpoint', interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run(other)
    directory = Path(other['runs_root']) / 'resumed_conditions_seed42/full'
    assert not (directory / 'test_probabilities.npz').exists()
    monkeypatch.setattr(runner, 'save_checkpoint', save)
    result = runner.run(other, resume=True)
    actual = runner.load_checkpoint(result / 'latest.pt')
    for key in expected['model']:
        assert torch.equal(expected['model'][key], actual['model'][key])
    predictions = json.loads((result / 'test_predictions.json').read_text())
    assert len(predictions) == 6  # two clips each still contribute one recording result
    subprocess.run([sys.executable, 'scripts/evaluate.py', '--run-dir', str(result)], check=True, capture_output=True)
    assert json.loads((result / 'metrics.json').read_text()) == json.loads((result / 'reevaluation.json').read_text())
    report = tmp_path / 'report.md'
    subprocess.run([sys.executable, 'scripts/aggregate_results.py', '--runs-root', cfg['runs_root'], '--out', str(report)],
                   check=True, capture_output=True)
    assert report.with_name('classification_summary.csv').exists()
    assert 'Macro-F1' in report.read_text()
    state_before = (result / 'status.json').read_bytes()
    (Path(cfg['data']['cache_root']) / 'p0_normal.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        runner.run(other, resume=True)
    assert (result / 'status.json').read_bytes() == state_before


def test_classification_smoke_never_publishes_test_metrics(condition_config):
    result = runner.run(condition_config, smoke=True)
    assert json.loads((result / 'status.json').read_text())['status'] == 'ready'
    assert not (result / 'metrics.json').exists()
    assert not (result / 'test_probabilities.npz').exists()


def test_missing_class_blocks_before_training(condition_config):
    path = Path(condition_config['data']['manifest'])
    data = json.loads(path.read_text())
    data['recordings'] = [r for r in data['recordings'] if not (r['split'] == 'test' and r['condition'] == 'fast')]
    atomic_json(path, data)
    with pytest.raises(Exception, match='Missing target class in test'):
        runner.read_data(condition_config)


def test_fixed_feature_control_fits_only_training_data(condition_config, monkeypatch):
    from thermal_gait.models.temporal import ImageBaseline
    monkeypatch.setattr(runner, 'build_model', lambda *a, **k: ImageBaseline())
    result = runner.run(condition_config)
    assert json.loads((result / 'status.json').read_text())['status'] == 'completed'
    assert (result / 'class_centroids.npz').exists()
    rows = [dict(condition=c) for c in LABELS]
    features = np.eye(3)
    centers = fit_centroids(features, rows)
    assert np.array_equal(centers, features)
    assert np.array_equal(centroid_probabilities(features, centers).argmax(1), np.arange(3))


def test_speed_classifier_fits_train_only_and_checks_provenance(condition_config, tmp_path, monkeypatch):
    import runpy
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    classify = runpy.run_path('scripts/classify_speed.py')['classify']
    manifest = Path(condition_config['data']['manifest'])
    rows = json.loads(manifest.read_text())['recordings']
    for row in rows:
        row['body_heights_per_frame'] = {'normal': 1., 'bag': 3., 'fast': 100.}[row['condition']]
        if row['split'] != 'train':
            row['body_heights_per_frame'] += .1
    measurements = tmp_path / 'measurements.json'
    atomic_json(measurements, rows)
    out = tmp_path / 'speed_result'
    classify(measurements, manifest, out, 'bag_classification', 'body_heights_per_frame')
    provenance = json.loads((out / 'provenance.json').read_text())
    assert provenance['mean'] == [2.]  # excludes fast and validation/test statistics
    assert provenance['scale'] == [1.]
    metrics = json.loads((out / 'metrics.json').read_text())
    assert metrics['test']['overall']['accuracy'] == 1
    assert metrics['test']['overall']['recordings'] == 4
    with pytest.raises(FileExistsError):
        classify(measurements, manifest, out, 'bag_classification', 'body_heights_per_frame')
    rows[-1]['person_id'] = 'different'
    atomic_json(measurements, rows)
    with pytest.raises(ValueError, match='provenance'):
        classify(measurements, manifest, tmp_path / 'bad', 'bag_classification', 'body_heights_per_frame')


def test_gaitpart_condition_head_backpropagates_into_backbone():
    from thermal_gait.training.conditions import ConditionHead
    class Parts(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(5, 2048)
            self.provenance = {'name': 'synthetic_parts'}
        def forward(self, x):
            return {'embedding': nn.functional.normalize(self.encoder(x), dim=1), 'logits': None}
    model = ConditionHead(Parts(), 2048, 3)
    loss, _ = classification_loss(model(torch.randn(4, 5)), torch.tensor([0, 1, 2, 0]), {})
    loss.backward()
    assert model.backbone.encoder.weight.grad.abs().sum() > 0
    assert model.classifier.weight.grad.abs().sum() > 0


def test_all_presets_keep_tasks_and_binary_exclusion():
    for name, task, conditions in [('conditions', 'condition_classification', ['normal', 'bag', 'fast']),
                                   ('bag', 'bag_classification', ['normal', 'bag'])]:
        configs = list(Path('configs', name).glob('*.yaml'))
        assert len(configs) == 15
        for path in configs:
            cfg = load_config(path)
            assert cfg['task'] == task
            assert cfg['training']['triplet_weight'] == 0
            assert cfg['data']['include_conditions'] == conditions
            assert cfg['training']['batch_size'] > 1


def test_mask_eligibility_does_not_reduce_thermal_cohort(condition_config):
    manifest = Path(condition_config['data']['manifest'])
    data = json.loads(manifest.read_text())
    for row in data['recordings']:
        row['mask_valid_indices'] = [] if row['sequence_id'] == 'p0_normal' else row['frame_indices']
    atomic_json(manifest, data)
    thermal, _ = runner.read_data(condition_config)
    assert sum(map(len, thermal.values())) == 24
    mask_config = copy.deepcopy(condition_config)
    mask_config['data']['representation'] = 'silhouette'
    silhouette, _ = runner.read_data(mask_config)
    assert sum(map(len, silhouette.values())) == 23
    assert {r['person_id']: r['split'] for rows in thermal.values() for r in rows} == {
        r['person_id']: r['split'] for rows in silhouette.values() for r in rows}


def test_smoke_rejects_classifier_missing_eval_logits(condition_config, monkeypatch):
    class ReIDOnlyEval(TinyClassifier):
        def forward(self, x):
            output = super().forward(x)
            if not self.training:
                output['logits'] = None
            return output
    monkeypatch.setattr(runner, 'build_model', lambda cfg, classes, *a, **k: ReIDOnlyEval(classes))
    path = runner.run(condition_config, smoke=True)
    status = json.loads((path / 'status.json').read_text())
    assert status['status'] == 'failed'
    assert 'eval logits' in status['reason']
