import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from indoor_cv import fold_groups, measure, variation, speed_predictions
from thermal_gait.data.prepare import retained_geometry


def test_indoor_folds_and_binary_speed():
    rows = [dict(person_id=str(i), condition=c, sequence_id=f'{i}_{c}')
            for i in range(24) for c in ('normal', 'bag', 'fast')]
    groups = fold_groups(rows)
    assert groups == fold_groups(rows[::-1])
    for fold in range(4):
        assigned = [dict(r, split='test' if groups[r['person_id']] == fold else 'train') for r in rows]
        measurements = {r['sequence_id']: {'body_heights_per_frame': float(r['condition']=='fast')} for r in rows}
        result = speed_predictions(assigned, 'pace_classification', measurements)
        assert len(result) == 12
        assert all(np.argmax(r['probabilities']) == int(r['sequence_id'].endswith('fast')) for r in result)


def test_area_and_speed_before_cropping(tmp_path):
    class Reader:
        def read(self, ref):
            frame = np.full((80, 120), 50, np.uint8)
            x = 20 + ref['index']
            frame[20:60, x:x+14] = 200
            return Image.fromarray(frame)
    reader = Reader()
    refs = [{'index': i} for i in range(20)]
    config = {'mode': 'retain_v3', 'work_width': 120}
    frames = [retained_geometry(reader.read(r), config) for r in refs]
    row = dict(frame_indices=list(range(20)), cache_path='example.npz')
    np.savez(tmp_path/'example.npz', silhouette=[f['silhouette'] for f in frames])
    result = measure(reader, refs, config, row, tmp_path)
    assert result['detected'] == 20
    assert result['mask']['relative_mad'] == 0
    assert np.isclose(result['body_heights_per_frame'], 1/40)
    assert variation([.1,.5], [1,3])['median_absolute_step'] is None


def test_augmented_fold_keeps_held_out_people_out_of_outdoor_training():
    from outdoor_training import augmented_rows
    rows = [dict(person_id=str(i), sequence_id=str(i), condition='fast', environment='indoor',
                 split=('train', 'val', 'test')[i//2], source_recording_id=str(i),
                 frame_indices=[1], visual_signal_indices=[1], content_fingerprint=str(i),
                 cache_sha256=str(i)) for i in range(6)]
    outdoor = [dict(rows[0], person_id=str(i), sequence_id=f'o{i}', source_recording_id=f'o{i}',
                    content_fingerprint=f'o{i}', environment='outdoor') for i in range(7)]
    result = augmented_rows(rows, [*rows, *outdoor])
    assert result[:6] == rows
    assert [(r['person_id'], r['split']) for r in result[6:]] == [('0','train'), ('1','train'), ('6','train')]
