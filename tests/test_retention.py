import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from thermal_gait.data.audit import audit
from thermal_gait.data.prepare import (preprocess_frame, prepare, retained_geometry,
                                      representation_starts, valid_starts)
from thermal_gait.data.dataset import ClipDataset
from thermal_gait.evaluation.speed import foreground_geometry, measure_clip
from thermal_gait.utils import file_hash

V3 = {'mode': 'retain_v3', 'work_width': 100, 'thermal_size': [80, 100],
      'silhouette_size': [64, 44], 'exclude_regions': []}


@pytest.mark.parametrize('background,person,box', [
    (30, 200, (0, 15, 15, 65)),  # touches edge
    (200, 30, (40, 15, 55, 65)),  # dark display polarity
    (80, 90, (40, 15, 55, 65)),  # weak contrast (< legacy 15)
    (30, 200, (30, 25, 70, 60)),  # wide silhouette / bag
])
def test_keep_real_frame_despite_legacy_rejection(background, person, box):
    array = np.full((80, 100), background, dtype=np.uint8)
    x0, y0, x1, y1 = box
    array[y0:y1, x0:x1] = person
    image = Image.fromarray(array)
    old, _ = preprocess_frame(image, {'work_width': 100})
    assert old is None
    new, _ = preprocess_frame(image, V3)
    assert np.array_equal(new['thermal'], array)  # no mask multiplication or intensity stretching
    assert new['mask_valid']
    assert new['silhouette'].max() == 255
    geometry = foreground_geometry(image, V3)
    assert np.array_equal(geometry['silhouette'], new['silhouette'])


def test_mask_failure_does_not_cut_thermal_timeline_or_invent_silhouettes():
    row = {'frame_indices': list(range(200)), 'mask_valid_indices': [i for i in range(200) if i % 10 != 9]}
    assert len(representation_starts(row, 'thermal', 16)) == 185
    assert len(representation_starts(row, 'silhouette', 16)) == 0
    assert len(representation_starts(row, 'context', 16)) == 0
    array = np.full((80, 100), 80, dtype=np.uint8)
    result, flag = preprocess_frame(Image.fromarray(array), V3)
    assert flag == 'flat_frame' and not result['mask_valid']
    assert not result['silhouette'].any()
    # Black mask placeholders are not eligible inputs to silhouette models.
    row.update(sequence_id='example')
    with pytest.raises(ValueError, match='no valid'):
        ClipDataset([row], '.', 'silhouette', 16)


def test_actual_source_gaps_are_never_filled():
    row = {'frame_indices': list(range(8)) + list(range(9, 17)), 'mask_valid_indices': list(range(17))}
    assert len(representation_starts(row, 'thermal', 16)) == 0
    assert len(valid_starts(row['frame_indices'], 16)) == 0


def test_completely_flat_clips_are_not_sampled_as_thermal_inputs():
    row = {'frame_indices': list(range(32)), 'visual_signal_indices': [31]}
    assert representation_starts(row, 'thermal', 16).tolist() == [16]


def test_missing_foreground_is_unavailable_motion_not_zero_speed():
    geom = retained_geometry(Image.fromarray(np.full((80, 100), 80, dtype=np.uint8)), V3)
    result = measure_clip(list(range(16)), [geom] * 16, {})
    assert result['measurement_status'] == 'unavailable'
    assert result['image_px_per_frame'] is None


@pytest.fixture
def retained_data(tmp_path):
    root = tmp_path / 'raw'
    for p in range(6):
        for c, condition in enumerate(['normal', 'bag', 'fast']):
            folder = root / 'all_squash_data_gray_frames_1' / f'Synthetic{p}_{condition}'
            folder.mkdir(parents=True)
            for t in range(32):
                a = np.full((80, 100), 20 + p, dtype=np.uint8)
                if t % 10 != 9:
                    # Edge foreground discarded by v2, plus occasional real flat frames.
                    a[15:65, :15] = 140 + p * 10 + c * 3 + t
                Image.fromarray(a).save(folder / f'{t}.png')
    # A completely blank recording should still be explicitly rejected.
    blank = root / 'all_squash_data_gray_frames_1' / 'Blank_normal'
    blank.mkdir(parents=True)
    for t in range(32):
        Image.fromarray(np.full((80, 100), 20, dtype=np.uint8)).save(blank / f'{t}.png')
    inventory = tmp_path / 'audit'
    audit(root, inventory, full_hash=True)
    cfg = {'data_root': str(root), 'inventory': str(inventory / 'inventory.json'),
           'cache_root': str(tmp_path / 'cache'), 'representation': 'gray',
           'minimum_clip_length': 16, 'required_conditions': [], 'preprocessing': V3}
    return cfg


def test_retention_is_recording_wide_and_cache_versioned(retained_data):
    cfg = retained_data
    manifest = prepare(cfg)
    assert len(manifest['recordings']) == 18
    assert len(manifest['rejected']) == 1 and manifest['rejected'][0]['reason'] == 'no_visual_signal'
    assert all(r['frame_indices'] == list(range(32)) for r in manifest['recordings'])
    assert all(len(r['mask_valid_indices']) == 29 for r in manifest['recordings'])
    cache = Path(cfg['cache_root'])
    assert json.loads((cache / 'preprocessing.json').read_text())['version'] == 'thermal-retain-v3'
    d = json.loads((cache / 'preparation_diagnostics.json').read_text())
    assert d['representation_coverage']['thermal']['indoor']['recordings'] == 18
    assert d['representation_coverage']['silhouette']['indoor']['recordings'] == 0
    dataset = ClipDataset(manifest['recordings'], cache, 'thermal', 16)
    assert dataset[0]['frames'].shape == (16, 1, 80, 100)
    before = {p: file_hash(p) for p in cache.glob('*.npz')}
    assert prepare(cfg) == manifest
    assert all(file_hash(p) == sha for p, sha in before.items())
    with pytest.raises(ValueError, match='Cache recipe changed'):
        prepare({**cfg, 'preprocessing': {**V3, 'mode': 'foreground_v2'}})


def test_v3_motion_pipeline_reports_missing_masks_without_dropping_records(retained_data, tmp_path, monkeypatch):
    from thermal_gait.evaluation import speed_runner
    from thermal_gait.utils import load_config
    cfg = retained_data
    manifest = prepare(cfg)
    monkeypatch.setattr(speed_runner, 'plots', lambda *args: 'Synthetic test; no plots')
    out = speed_runner.run_speed(cfg['data_root'], cfg['inventory'], cfg['cache_root'], tmp_path / 'motion',
                                 load_config('configs/classical_speed.yaml'), load_config('configs/evaluation.yaml'))
    records = json.loads((out / 'measurements.json').read_text())
    assert len(records) == len(manifest['recordings'])
    assert all(r['image_px_per_frame'] is None for r in records)
    assert json.loads((out / 'status.json').read_text())['status'] == 'completed'
