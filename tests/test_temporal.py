import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from thermal_gait.data.audit import audit, FrameReader
from thermal_gait.data.prepare import prepare, preprocess_frame, representation_starts
from thermal_gait.data.temporal import TemporalSequence, VERSION
from thermal_gait.data.dataset import ClipDataset
from thermal_gait.evaluation.speed import measure_clip
from tools.dataset_explorer.serve import Explorer
from thermal_gait.utils import file_hash, load_config

CFG = {'mode': 'background_v4', 'work_width': 160, 'thermal_size': [80, 160],
       'silhouette_size': [64, 44], 'exclude_regions': [], 'background_samples': 24}


def sequence(n=48, person=210, exposure=False, tag=0):
    base = np.tile(np.linspace(60, 110, 160).astype(np.uint8), (80, 1))
    base[5:70, 125:155] = 150 + tag  # large static warm structure
    images, truths = [], []
    for t in range(n):
        a = base.copy()
        x = 2 + 2*t
        mask = np.zeros(a.shape, dtype=bool)
        mask[20:62, x:x+10] = True
        mask[30:45, x+10:x+16] = True  # attached, cold bag
        a[20:62, x:x+10] = person + tag
        a[30:45, x+10:x+16] = 25 + tag
        if exposure:
            a = np.clip(a.astype(int) + (t % 9) - 4, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(a))
        truths.append(mask)
    return images, truths


class MemoryReader:
    def __init__(self, images):
        self.images = images
    def read(self, ref):
        return self.images[ref['position']]


def temporal(images, indices=None):
    refs = [{'index': i, 'position': p} for p, i in enumerate(indices if indices is not None else range(len(images)))]
    return TemporalSequence(MemoryReader(images), refs, CFG)


@pytest.mark.parametrize('person,exposure', [(210, False), (20, False), (210, True)])
def test_static_background_and_cold_bag_are_separated(person, exposure):
    images, truths = sequence(person=person, exposure=exposure)
    model = temporal(images)
    for i in range(len(images)):
        g = model.at(i)
        assert g['mask_valid']
        intersection = (g['mask'] & truths[i]).sum()
        assert intersection / (g['mask'] | truths[i]).sum() > .98
        assert not g['mask'][:, 125:].any()
        result, _ = preprocess_frame(None, CFG, g)
        assert np.array_equal(result['thermal'], np.asarray(images[i]))
        assert not np.array_equal(result['context'], result['thermal'])
    assert model.tracker.summary['uses_future_frames']


def test_seeking_replays_same_track_and_speed_is_correct():
    images, _ = sequence()
    model = temporal(images)
    expected = [model.at(i) for i in range(len(images))]
    for i in [20, 4, 30, 2, 47]:
        actual = model.at(i)
        assert np.array_equal(actual['mask'], expected[i]['mask'])
        assert actual['quality_flag'] == expected[i]['quality_flag']
    from thermal_gait.evaluation.speed import trajectory_speed
    value = trajectory_speed(range(16), [g['centroid'] for g in expected[:16]], [g['height'] for g in expected[:16]])
    assert value['image_px_per_frame'] == pytest.approx(2.)


def test_missing_masks_and_ambiguity_remain_explicit():
    images, _ = sequence()
    model = temporal(images)
    background = np.tile(np.linspace(60, 110, 160).astype(np.uint8), (80, 1))
    background[5:70, 125:155] = 150
    g = model.tracker.geometry(Image.fromarray(background), 0)
    assert not g['mask_valid']
    missing = measure_clip([0, 1, 2], [g]*3, {})
    assert missing['image_px_per_frame'] is None
    flat = model.tracker.geometry(Image.new('L', (160, 80), 80), 1)
    assert not flat['mask_valid'] and flat['quality_flag'] == 'flat_frame'
    two = background.copy()
    two[20:62, 15:25] = 210
    two[20:62, 85:95] = 210
    model.tracker.reset()
    g = model.tracker.geometry(Image.fromarray(two), 0)
    assert not g['mask_valid'] and g['quality_flag'] == 'ambiguous_initial_target'
    wide = background.copy()
    wide[:60, :120] = 240
    g = model.tracker.geometry(Image.fromarray(wide), 1)
    assert not g['mask_valid'] and g['quality_flag'] == 'widespread_change'


def test_target_jump_rejected_and_true_source_gap_resets_tracking():
    images, _ = sequence()
    model = temporal(images)
    assert model.at(0)['mask_valid']
    jumped = model.tracker.geometry(images[40], 1)
    assert not jumped['mask_valid'] and jumped['quality_flag'] == 'track_jump'
    after_gap = model.tracker.geometry(images[40], 5)
    assert after_gap['mask_valid'] and after_gap['quality_flag'] == 'initialized_foreground'
    row = {'frame_indices': [0, 1, 5, 6], 'mask_valid_indices': [0, 5, 6]}
    assert representation_starts(row, 'silhouette', 3).size == 0


def test_recording_context_required_and_overlay_excluded():
    with pytest.raises(ValueError, match='TemporalSequence'):
        preprocess_frame(Image.new('L', (160, 80)), CFG)
    images, _ = sequence()
    cfg = {**CFG, 'exclude_regions': [[0, 0, .2, .1]]}
    altered = []
    for i, im in enumerate(images):
        a = np.asarray(im).copy()
        a[:8, :32] = (i % 2)*255
        altered.append(Image.fromarray(a))
    refs = [{'index': i, 'position': i} for i in range(len(images))]
    model = TemporalSequence(MemoryReader(altered), refs, cfg)
    for i in range(8):
        g = model.at(i)
        assert not g['mask'][:8, :32].any()


@pytest.fixture
def prepared_v4(tmp_path):
    root = tmp_path / 'raw'
    for person in range(6):
        for condition in ['normal', 'bag', 'fast']:
            folder = root / 'all_squash_data_gray_frames_1' / f'Synthetic{person}_{condition}'
            folder.mkdir(parents=True)
            tag = person*3 + ['normal', 'bag', 'fast'].index(condition)
            images, _ = sequence(tag=tag)
            for t, image in enumerate(images):
                image.save(folder / f'{t}.png')
    short = root / 'all_squash_data_gray_frames_1' / 'TooShort_normal'
    short.mkdir()
    images[0].save(short/'0.png')
    manifest_dir = tmp_path / 'audit'
    audit(root, manifest_dir, full_hash=True)
    cfg = {'data_root': str(root), 'inventory': str(manifest_dir / 'inventory.json'),
           'cache_root': str(tmp_path / 'cache'), 'representation': 'gray',
           'minimum_clip_length': 16, 'required_conditions': [], 'preprocessing': CFG}
    manifest = prepare(cfg)
    return cfg, manifest


def test_pipeline_cache_qc_and_explorer_agree(prepared_v4):
    cfg, manifest = prepared_v4
    cache = Path(cfg['cache_root'])
    assert len(manifest['recordings']) == 18
    assert len(manifest['rejected']) == 1
    assert manifest['rejected'][0]['reason'] == 'no_contiguous_clip'
    assert json.loads((cache/'preprocessing.json').read_text())['version'] == VERSION
    row = manifest['recordings'][0]
    assert len(row['mask_valid_indices']) == 48
    assert len(row['mask_diagnostics']) == 48
    assert Image.open(cache/'qc'/f"{row['sequence_id']}.png").size == (1024, 560)
    assert ClipDataset(manifest['recordings'], cache, 'silhouette', 16)[0]['frames'].shape == (16, 1, 64, 44)
    before = file_hash(cache/row['cache_path'])
    assert prepare(cfg) == manifest
    assert before == file_hash(cache/row['cache_path'])
    with pytest.raises(ValueError, match='Cache recipe changed'):
        prepare({**cfg, 'preprocessing': {**CFG, 'mode': 'retain_v3'}})
    app = Explorer(cfg['data_root'], cfg['inventory'], cache_root=cache)
    key = row['sequence_id']
    with np.load(cache/row['cache_path']) as saved:
        for position in [30, 2, 47]:
            g = app.geometry(key, position)
            assert np.array_equal(g['silhouette'], saved['silhouette'][position])
            assert app.inspect(key, position)['detection']
    for stage in ['overlay', 'live_silhouette', 'live_background', 'live_difference']:
        assert Image.open(io.BytesIO(app.frame(key, 20, stage, 'fast'))).width > 0
    previous = app.geometry(key, 20)['mask'].copy()
    state = app.temporal[key]
    app.set_exclusions(key, [[0, .15, .75, .9]])
    changed = app.geometry(key, 20)
    assert app.temporal[key] is not state
    assert not (changed['mask'] & ~changed['allowed']).any()
    assert not np.array_equal(changed['mask'], previous)
    app.set_exclusions(key, None)
    assert np.array_equal(app.geometry(key, 20)['mask'], previous)


def test_classical_speed_replays_background_preprocessing(prepared_v4, tmp_path, monkeypatch):
    from thermal_gait.evaluation import speed_runner
    cfg, manifest = prepared_v4
    monkeypatch.setattr(speed_runner, 'plots', lambda *args: 'Synthetic test')
    out = speed_runner.run_speed(cfg['data_root'], cfg['inventory'], cfg['cache_root'], tmp_path/'motion',
                                 load_config('configs/classical_speed.yaml'), load_config('configs/evaluation.yaml'))
    measurements = json.loads((out/'measurements.json').read_text())
    assert len(measurements) == len(manifest['recordings'])
    assert all(r['image_px_per_frame'] == pytest.approx(2.) for r in measurements)
