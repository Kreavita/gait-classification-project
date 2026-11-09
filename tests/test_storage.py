"""Storage migration must preserve audited inputs and work after ZIP removal."""
import io
import json
from pathlib import Path
import runpy
import zipfile

from PIL import Image
import pytest

from thermal_gait.data.audit import audit, FrameReader
from thermal_gait.data.storage import extraction_catalog, source_exists


@pytest.fixture
def extracted_dataset(tmp_path, monkeypatch):
    monkeypatch.delenv('EXTRACTED_ROOT', raising=False)
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    extract = runpy.run_path('scripts/extract_dataset.py')['extract']
    data = tmp_path / 'zips'
    data.mkdir()
    archive = data / 'EJUST-GAIT-Thermal-1_part_001.zip'
    prefix = 'derived_data/all_squash_data_gray_frames_1/Example_normal/'
    image = io.BytesIO()
    Image.new('L', (40, 30), 80).save(image, format='PNG')
    # Deliberately nonlexical order: provenance should survive migration exactly.
    with zipfile.ZipFile(archive, 'w') as z:
        for i in [2, 0, 1]:
            z.writestr(prefix + f'{i}.png', image.getvalue())
    manifests = tmp_path / 'manifests'
    original = audit(data, manifests, full_hash=True, verify_images=True, expected_archives=1)
    primary = tmp_path / 'extracted'
    extract(data, primary, manifests / 'audit.json')
    monkeypatch.setenv('EXTRACTED_ROOT', str(primary))
    return data, archive, manifests, primary, original, extract


def test_audit_read_and_reverify_without_zips(extracted_dataset, monkeypatch):
    data, archive, manifests, primary, original, extract = extracted_dataset
    archive.unlink()
    data.rmdir()
    def no_zip(*args, **kwargs):
        raise AssertionError('ZIPs must not be opened for a complete primary source')
    monkeypatch.setattr(zipfile, 'ZipFile', no_zip)
    extract(data, primary, manifests / 'audit.json')
    result = audit(data, manifests, full_hash=True, verify_images=True, expected_archives=1)
    assert result['inventory_sha256'] == original['inventory_sha256']
    assert result['archives'] == original['archives']
    assert result['source_checks'] == {'extracted_files': 3, 'zip_members': 0}
    assert result['training_blockers'] == []
    ref = json.loads((manifests / 'inventory.json').read_text())['recordings'][0]['frames'][0]
    assert source_exists(data, ref)
    with FrameReader(data) as reader:
        assert reader.read(ref).size == (40, 30)
    monkeypatch.delenv('EXTRACTED_ROOT')
    assert audit(primary, manifests, expected_archives=1)['inventory_sha256'] == original['inventory_sha256']


def test_missing_file_falls_back_without_caching_and_can_be_repaired(extracted_dataset):
    data, archive, manifests, primary, original, extract = extracted_dataset
    missing = next(primary.rglob('0.png'))
    missing.unlink()
    result = audit(data, manifests, full_hash=True, verify_images=True, expected_archives=1)
    assert result['inventory_sha256'] == original['inventory_sha256']
    assert result['source_checks'] == {'extracted_files': 2, 'zip_members': 1}
    assert not missing.exists()  # Reading a fallback never extracts/caches it.
    extract(data, primary, manifests / 'audit.json')
    assert missing.is_file()
    missing.unlink()
    archive.unlink()
    with pytest.raises(FileNotFoundError):
        audit(data, manifests, full_hash=True)


def test_corruption_is_not_hidden_by_zip_fallback(extracted_dataset):
    data, archive, manifests, primary, _, extract = extracted_dataset
    next(primary.rglob('0.png')).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='verified provenance'):
        audit(data, manifests, full_hash=True)
    with pytest.raises(ValueError, match='refusing overwrite'):
        extract(data, primary, manifests / 'audit.json')


def test_old_catalog_upgrade_and_extra_files(extracted_dataset):
    data, archive, manifests, primary, original, extract = extracted_dataset
    state_path = next((primary / '.extraction').glob('*.json'))
    state = json.loads(state_path.read_text())
    state.pop('archive')
    state.pop('member_order')
    state_path.write_text(json.dumps(state))
    archive.unlink()
    extract(data, primary, manifests / 'audit.json')
    assert extraction_catalog(primary)[archive.name]['archive'] == original['archives'][0]
    result = audit(data, manifests, full_hash=True, expected_archives=1)
    assert result['inventory_sha256'] == original['inventory_sha256']
    (primary / archive.name / 'unexpected.txt').write_text('extra')
    result = audit(data, manifests.parent / 'new_manifest', full_hash=True, expected_archives=1)
    assert 'unrecognized_files' in result['training_blockers']
    assert result['unknown_files'][0]['reason'] == 'not in extraction inventory'


def test_incomplete_catalog_requires_fallback(extracted_dataset):
    data, archive, manifests, primary, _, _ = extracted_dataset
    state_path = next((primary / '.extraction').glob('*.json'))
    state = json.loads(state_path.read_text())
    state['complete'] = False
    state_path.write_text(json.dumps(state))
    archive.unlink()
    with pytest.raises(FileNotFoundError, match='Incomplete extraction'):
        audit(data, manifests, full_hash=True)
