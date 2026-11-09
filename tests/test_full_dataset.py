import json
import zipfile

import pytest

from thermal_gait.data.audit import audit, parse_frame, asset_kind
from thermal_gait.data.prepare import prepare
from thermal_gait.data.splits import make_splits, validate_splits
from test_data import jpeg, rows_for_splits


def test_outdoor_tags_separate_recordings_not_people():
    root = 'derived_data/all_tennis_data_gray_frames/'
    a = parse_frame(root + 'Example Person-3rd-normal/0.jpg')
    b = parse_frame(root + 'Example Person-4th-normal/0.jpg')
    c = parse_frame(root + 'Example Person-4th speed/1.jpeg')
    assert a['person_id'] == b['person_id'] == c['person_id']
    assert a['source_recording_id'] != b['source_recording_id']
    assert c['condition'] == 'fast' and c['environment'] == 'outdoor'
    with pytest.raises(ValueError):
        parse_frame(root + 'Example_normal_4th/0.jpg')
    with pytest.raises(ValueError):
        parse_frame(root + 'Example_normal/-1.jpg')


def test_metadata_resolves_ambiguous_names_and_preserves_derivatives():
    metadata = {}
    paths = []
    for rep, folder in [('all_tennis_data_gray_frames', 'EX_normal_4th'),
                        ('all_tennis_data_RGB_frames', 'Example-4th-normal')]:
        key = rep + '/' + folder
        metadata[key] = dict(subject='subject-01', recording='outdoor-session-4-normal',
                             condition='normal', environment='outdoor', reviewed=True)
        paths.append(parse_frame('derived_data/' + key + '/0.jpg', recording_metadata=metadata))
    assert paths[0]['person_id'] == paths[1]['person_id']
    assert paths[0]['source_recording_id'] == paths[1]['source_recording_id']
    assert all(p['identity_reviewed'] for p in paths)


def test_auxiliary_modalities_are_not_silent_training_inputs():
    assert asset_kind('original_data/outdoors_tennis_playground/Example.mov') == 'original_video'
    assert asset_kind('derived_data/all_ tennis_keypoints/Example.csv') == 'pose_keypoints'
    assert asset_kind('derived_data/all_tennis_data_Gray_Frames_cut/male/test/0.jpg') == 'provided_crop_split'
    assert asset_kind('derived_data/all_squash_data_RGB_frames_pose/Example/0.jpg') == 'pose_overlay'


def test_stratified_splits_are_disjoint_and_order_independent():
    rows = rows_for_splits()
    rows += [{**r, 'person_id': 'out' + r['person_id'], 'sequence_id': 'out' + r['sequence_id'],
              'source_recording_id': 'out' + r['source_recording_id'],
              'content_fingerprint': 'out' + r['content_fingerprint'], 'environment': 'outdoor'}
             for r in rows_for_splits()]
    assigned = make_splits(rows, stratify_environment=True)
    validate_splits(assigned)
    assert assigned == make_splits(rows[::-1], stratify_environment=True)[::-1]
    for split in ['train', 'val', 'test']:
        assert {r['environment'] for r in assigned if r['split'] == split} == {'indoor', 'outdoor'}


def test_audit_blocks_unknown_files_review_and_archive_set(tmp_path):
    with zipfile.ZipFile(tmp_path / 'sample.zip', 'w') as archive:
        archive.writestr('derived_data/all_tennis_data_gray_frames/Example-4th-normal/0.jpg', jpeg())
        archive.writestr('unknown/Example/0.jpg', jpeg())
        archive.writestr('original_data/outdoors_tennis_playground/Example.mov', b'video')
    result = audit(tmp_path, tmp_path / 'audit', require_metadata=True, expected_archives=57)
    assert set(result['training_blockers']) == {'unrecognized_files', 'recording_identity_review_required', 'archive_set_mismatch'}
    assert len(result['assets']) == 1
    assert result['environment_counts']['outdoor'] == 1
    with pytest.raises(ValueError, match='Audit blocks training'):
        prepare(dict(data_root=str(tmp_path), inventory=str(tmp_path / 'audit/inventory.json')))


def test_reviewed_audit_preserves_inventory_and_reports_sensor_not_frame_fps(tmp_path):
    key = 'all_tennis_data_gray_frames/Example_normal'
    with zipfile.ZipFile(tmp_path / 'EJUST-GAIT-Thermal-1_part_001.zip', 'w') as archive:
        archive.writestr('derived_data/' + key + '/0.jpg', jpeg())
    mapping = {key: dict(subject='s1', recording='r1', environment='outdoor', condition='normal', reviewed=True)}
    result = audit(tmp_path, tmp_path / 'audit', recording_metadata=mapping,
                   require_metadata=True, expected_archives=1, full_hash=True, verify_images=True)
    assert result['training_blockers'] == []
    row = json.loads((tmp_path / 'audit/inventory.json').read_text())['recordings'][0]
    assert row['fps'] is None and row['reported_sensor_fps'] == 8.7
    mapping[key]['subject'] = 'different'
    before = (tmp_path / 'audit/inventory.json').read_bytes()
    with pytest.raises(ValueError, match='Inventory changed'):
        audit(tmp_path, tmp_path / 'audit', recording_metadata=mapping)
    assert (tmp_path / 'audit/inventory.json').read_bytes() == before


def test_full_preparation_with_gaps_stratification_and_reviewed_metadata(tmp_path):
    import io
    import numpy as np
    from PIL import Image
    mapping = {}
    with zipfile.ZipFile(tmp_path / 'synthetic.zip', 'w') as archive:
        for person in range(12):
            env = 'indoor' if person < 6 else 'outdoor'
            directory = 'all_squash_data_gray_frames_1' if person < 6 else 'all_tennis_data_gray_frames'
            for condition in ['normal', 'bag', 'fast']:
                key = f'{directory}/Test{person}_{condition}'
                mapping[key] = dict(subject=f'p{person}', recording=f'p{person}-{condition}',
                                    environment=env, condition=condition, reviewed=True)
                for frame in [0, 1, 2, 3, 8, 9, 10, 11]:
                    pixels = np.full((80, 100), 30 + person, dtype=np.uint8)
                    pixels[15:65, 40:50] = 170 + person + frame + ['normal', 'bag', 'fast'].index(condition) * 20
                    stream = io.BytesIO()
                    Image.fromarray(pixels).save(stream, format='JPEG')
                    archive.writestr('derived_data/' + key + f'/{frame}.jpeg', stream.getvalue())
    audit(tmp_path, tmp_path / 'audit', recording_metadata=mapping, full_hash=True, require_metadata=True)
    cfg = dict(data_root=str(tmp_path), inventory=str(tmp_path / 'audit/inventory.json'),
               cache_root=str(tmp_path / 'cache'), representation='gray', stratify_environment=True,
               minimum_clip_length=4, required_conditions=['normal', 'bag', 'fast'],
               preprocessing=dict(work_width=100, thermal_size=[32, 32]))
    manifest = prepare(cfg)
    assert len(manifest['recordings']) == 36
    assert manifest == prepare(cfg)
    for split in ['train', 'val', 'test']:
        assert {r['environment'] for r in manifest['recordings'] if r['split'] == split} == {'indoor', 'outdoor'}
    assert all(r['frame_indices'] == [0, 1, 2, 3, 8, 9, 10, 11] for r in manifest['recordings'])


def test_dataset_label_policy_applies_aliases_without_claiming_review(tmp_path):
    from thermal_gait.data.audit import pseudonym
    policy = dict(schema_version=1, mode='dataset_labels_with_approved_aliases',
                  aliases={pseudonym('typo example', 'p_'): pseudonym('example', 'p_')})
    with zipfile.ZipFile(tmp_path / 'EJUST-GAIT-Thermal-1_part_001.zip', 'w') as archive:
        for rep in ('gray', 'RGB'):
            for folder in ('Example-3rd-normal', 'Typo Example-3rd-bag', 'Separate-3rd-normal'):
                archive.writestr(f'derived_data/all_tennis_data_{rep}_frames/{folder}/0.jpg', jpeg())
        archive.writestr('original_data/outdoors_tennis_playground/A_B_normal.mp4', b'auxiliary video')
    result = audit(tmp_path, tmp_path / 'labels', label_policy=policy, expected_archives=1)
    assert result['training_blockers'] == []
    assert result['identity_alias_recordings'] == 2
    assert result['identity_unreviewed_recordings'] == 6
    assert result['representations']['gray']['identities'] == 2
    inventory = json.loads((tmp_path / 'labels/inventory.json').read_text())
    rows = inventory['recordings']
    assert inventory['label_policy'] == policy
    assert all(not r['identity_reviewed'] for r in rows)
    normals = [r for r in rows if r['person_id'] == pseudonym('example', 'p_') and r['condition'] == 'normal']
    bags = [r for r in rows if r['condition'] == 'bag']
    assert len(normals) == len(bags) == 2
    assert len({r['source_recording_id'] for r in bags}) == 1  # RGB/gray derivatives
    assert normals[0]['source_recording_id'] != bags[0]['source_recording_id']
    assert bags[0]['person_id'] == normals[0]['person_id']
    assert len(result['assets']) == 1  # MP4 never becomes training frames
    strict = audit(tmp_path, tmp_path / 'strict', label_policy=policy, require_metadata=True)
    assert 'recording_identity_review_required' in strict['training_blockers']
    changed = {**policy, 'aliases': {}}
    with pytest.raises(ValueError, match='Inventory changed'):
        audit(tmp_path, tmp_path / 'labels', label_policy=changed)


def test_dataset_label_policy_keeps_real_integrity_blockers(tmp_path):
    policy = dict(schema_version=1, mode='dataset_labels_with_approved_aliases', aliases={})
    with zipfile.ZipFile(tmp_path / 'bad.zip', 'w') as archive:
        archive.writestr('derived_data/all_tennis_data_gray_frames/Example_normal/0.jpg', b'not an image')
        archive.writestr('unrecognized/file.jpg', b'unknown')
    result = audit(tmp_path, tmp_path / 'audit', label_policy=policy, expected_archives=57)
    assert set(result['training_blockers']) == {'unrecognized_files', 'image_decode_errors', 'archive_set_mismatch'}


def test_aliases_cannot_form_chains(tmp_path):
    from thermal_gait.data.audit import pseudonym
    a, b, c = [pseudonym(s, 'p_') for s in ('a', 'b', 'c')]
    with pytest.raises(ValueError, match='chains'):
        audit(tmp_path, tmp_path / 'audit', label_policy=dict(
            schema_version=1, mode='dataset_labels_with_approved_aliases', aliases={a: b, b: c}))


@pytest.mark.parametrize('outdoor_people', [1, 2, 3, 4, 5])
def test_small_environment_strata_keep_people_and_global_minimum(outdoor_people):
    rows = rows_for_splits()
    extra = [r for r in rows_for_splits() if r['person_id'] in
             sorted({r['person_id'] for r in rows_for_splits()})[:outdoor_people]]
    rows += [{**r, 'person_id': 'out' + r['person_id'], 'sequence_id': 'out' + r['sequence_id'],
              'source_recording_id': 'out' + r['source_recording_id'],
              'content_fingerprint': 'out' + r['content_fingerprint'], 'environment': 'outdoor'} for r in extra]
    with pytest.warns(RuntimeWarning, match='best-effort'):
        result = make_splits(rows, stratify_environment=True)
    with pytest.warns(RuntimeWarning):
        reversed_result = make_splits(rows[::-1], stratify_environment=True)
    assert result == reversed_result[::-1]
    validate_splits(result)
    assert {r['sequence_id'] for r in result} == {r['sequence_id'] for r in rows}
    n = len({r['person_id'] for r in rows})
    assert len({r['person_id'] for r in result if r['split'] == 'val'}) == max(2, round(.15 * n))
    assert len({r['person_id'] for r in result if r['split'] == 'test'}) == max(2, round(.15 * n))


def test_small_strata_do_not_relax_global_minimum():
    rows = rows_for_splits()
    keep = sorted({r['person_id'] for r in rows})[:5]
    rows = [{**r, 'environment': 'indoor' if r['person_id'] == keep[0] else 'outdoor'}
            for r in rows if r['person_id'] in keep]
    with pytest.raises(ValueError, match='six identities required overall'):
        make_splits(rows, stratify_environment=True)
