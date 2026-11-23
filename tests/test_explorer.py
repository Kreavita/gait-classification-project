import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import threading
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import zipfile

import numpy as np
from PIL import Image
import pytest

from tools.dataset_explorer.serve import Explorer, Server, byte_range, inventory_path, safe_path
from thermal_gait.data.audit import FrameReader
from thermal_gait.utils import file_hash


def test_inventory_resolution_preserves_explicit_paths(tmp_path):
    full = tmp_path / 'manifests_full_v2/inventory.json'
    legacy = tmp_path / 'manifests/inventory.json'
    with pytest.raises(ValueError, match='No inventory found') as missing:
        inventory_path(None, tmp_path, None)
    assert str(full) in str(missing.value)
    full.parent.mkdir()
    full.touch()
    assert inventory_path(None, tmp_path, None) == full
    assert inventory_path(None, tmp_path, str(legacy.parent)) == legacy
    assert inventory_path(legacy, tmp_path, str(full.parent)) == legacy
    legacy.parent.mkdir()
    legacy.touch()
    with pytest.raises(ValueError, match='Multiple inventories'):
        inventory_path(None, tmp_path, None)


def test_inventory_startup_errors_identify_file_and_cause(tmp_path):
    inventory = tmp_path / 'inventory.json'
    for contents, reason in [(None, 'missing'), ('', 'Invalid inventory JSON'),
                             ('{}', 'recordings list'), ('{"recordings":[]}', 'zero recordings')]:
        if contents is not None:
            inventory.write_text(contents)
        with pytest.raises(ValueError, match=reason) as problem:
            Explorer(tmp_path, inventory)
        assert str(inventory) in str(problem.value)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.delenv('EXTRACTED_ROOT', raising=False)
    image = Image.fromarray(np.pad(np.full((30, 10), 180, dtype=np.uint8), ((10,10),(15,15)), constant_values=30))
    buf = io.BytesIO(); image.save(buf, 'PNG'); pixels = buf.getvalue()
    archive = tmp_path / 'part.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('frames/a.png', pixels)
        z.writestr('original_data/indoors_squash_court/A_B_normal.mp4', b'0123456789abcdef')
    import hashlib
    ref = {'archive': archive.name, 'path': 'frames/a.png', 'index': 0,
           'fingerprint': hashlib.sha256(pixels).hexdigest()}
    row = {'sequence_id': 'rec_test_gray', 'person_id': 'p_test', 'source_recording_id': 'rec_test',
           'environment': 'indoor', 'condition': 'normal', 'representation': 'gray', 'num_frames': 1,
           'recording_key': '<unsafe label>', 'frames': [ref]}
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'recordings': [row]}))
    audit = tmp_path / 'audit.json'
    audit.write_text(json.dumps({'archives': [{'name': archive.name, 'sha256': file_hash(archive)}],
        'assets': [{'archive': archive.name, 'path': 'original_data/indoors_squash_court/A_B_normal.mp4', 'kind': 'original_video'}]}))
    return tmp_path, inventory, audit, row


@pytest.fixture
def service(sample):
    root, inv, audit, row = sample
    app = Explorer(root, inv, audit)
    server = Server(('127.0.0.1', 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    yield f'http://127.0.0.1:{server.server_port}', app
    server.shutdown(); server.server_close(); app.reader.close(); thread.join()


def test_catalog_profiles_frames_and_inspection(service):
    base, app = service
    with urlopen(base+'/api/catalog') as response:
        catalog = json.load(response)
    assert catalog['persons'] == 1 and len(catalog['videos']) == 1
    assert catalog['recordings'][0]['label'] == '<unsafe label>'
    with urlopen(base+'/api/people/p_test') as response:
        assert len(json.load(response)['recordings']) == 1
    for stage in ['raw', 'overlay', 'live_thermal', 'live_silhouette', 'live_context']:
        with urlopen(base+'/api/frames/rec_test_gray?stage='+stage) as response:
            assert response.headers['Content-Type'] == 'image/jpeg'
            assert Image.open(io.BytesIO(response.read())).width > 0
    with urlopen(base+'/api/inspection/rec_test_gray') as response:
        result = json.load(response)
    assert result['detection'] and len(result['bbox_source_pixels']) == 4
    with pytest.raises(HTTPError) as exc:
        urlopen(base+'/api/frames/rec_test_gray?position=99')
    assert exc.value.code == 400
    with pytest.raises(HTTPError) as exc:
        urlopen(base+'/api/frames/missing')
    assert exc.value.code == 404


def test_zip_video_ranges_and_head(service):
    base, app = service
    url = base+'/api/videos/'+next(iter(app.assets))+'/source'
    with urlopen(Request(url, headers={'Range':'bytes=3-6'})) as response:
        assert response.status == 206 and response.read() == b'3456'
        assert response.headers['Content-Range'] == 'bytes 3-6/16'
    with urlopen(Request(url, method='HEAD')) as response:
        assert response.headers['Content-Length'] == '16' and response.read() == b''
    with pytest.raises(HTTPError) as exc:
        urlopen(Request(url, headers={'Range':'bytes=999-'}))
    assert exc.value.code == 416
    assert byte_range('bytes=-4', 16) == (12,15,True)


def test_paths_cannot_escape(tmp_path):
    for path in ['../x','/tmp/x','a/../../x','a\\..\\x']:
        with pytest.raises(ValueError): safe_path(tmp_path,path)


def test_extraction_is_resumable_and_used_by_readers(sample, monkeypatch):
    root, inv, audit, row = sample
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    extract = runpy.run_path('scripts/extract_dataset.py')['extract']
    out = root / 'extracted'
    before = file_hash(root/'part.zip')
    extract(root,out,audit)
    extract(root,out,audit)
    assert file_hash(root/'part.zip') == before
    monkeypatch.setenv('EXTRACTED_ROOT',str(out))
    # Both frame and original-video reads work without opening the original ZIP.
    (root/'part.zip').rename(root/'temporarily_unavailable.zip')
    extract(root,out,audit)
    with FrameReader(root) as reader:
        assert reader.read(row['frames'][0]).size == (40,50)
    app = Explorer(root,inv,audit)
    with app.member(next(iter(app.assets.values()))) as (stream,size):
        assert stream.read() == b'0123456789abcdef'
    (root/'temporarily_unavailable.zip').rename(root/'part.zip')
    (out/'part.zip/frames/a.png').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='refusing overwrite'): extract(root,out,audit)
    with FrameReader(root) as reader:
        with pytest.raises(ValueError,match='audited inventory'): reader.read(row['frames'][0])
    assert not (out/'.extraction/running.lock').exists()


@pytest.mark.skipif(not shutil.which('ffmpeg'),reason='FFmpeg required')
def test_ffmpeg_stream_without_extraction(sample):
    root, inv, audit, row = sample
    movie = root/'synthetic.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=blue:s=64x48:r=8',
                    '-t','0.5','-c:v','libx264','-pix_fmt','yuv420p',str(movie)],check=True)
    data=json.loads(audit.read_text()); asset=data['assets'][0]
    with zipfile.ZipFile(root/'part.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(movie,asset['path'])
    app=Explorer(root,inv,audit); server=Server(('127.0.0.1',0),app)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with urlopen(f'http://127.0.0.1:{server.server_port}/api/videos/{next(iter(app.assets))}/preview',timeout=20) as response:
            assert response.headers['Content-Type'].startswith('multipart/')
            assert b'image/jpeg' in response.read()
    finally:
        server.shutdown();server.server_close();app.reader.close();thread.join()


def test_saved_cache_views_do_not_require_raw_extraction(sample):
    root, inv, audit, row = sample
    cache=root/'cache';cache.mkdir()
    np.savez_compressed(cache/'rec_test_gray.npz',thermal=np.full((1,8,8),90,dtype=np.uint8),
                        silhouette=np.zeros((1,8,8),dtype=np.uint8),context=np.full((1,8,8),20,dtype=np.uint8))
    saved={**row,'frame_indices':[0],'mask_valid_indices':[], 'cache_path':'rec_test_gray.npz', 'split':'train'}
    (cache/'split_manifest.json').write_text(json.dumps({'inventory_sha256':file_hash(inv),'recordings':[saved]}))
    (cache/'preprocessing.json').write_text(json.dumps({'version':'thermal-retain-v3','config':{'mode':'retain_v3'}}))
    app=Explorer(root,inv,audit,cache)
    (root/'part.zip').rename(root/'original_not_needed.zip')
    assert app.detail(row['sequence_id'])['eligible_windows_16']['silhouette']==0
    assert Image.open(io.BytesIO(app.frame(row['sequence_id'],0,'cached_silhouette','fast'))).width>0
    app.reader.close()
    (cache/'split_manifest.json').write_text(json.dumps({'inventory_sha256':'wrong','recordings':[]}))
    with pytest.raises(ValueError,match='inventory differ'):Explorer(root,inv,audit,cache)


def test_extraction_rejects_zip_traversal(sample, monkeypatch):
    root, inv, audit, row=sample
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    extract=runpy.run_path('scripts/extract_dataset.py')['extract']
    with zipfile.ZipFile(root/'bad.zip','w') as z:z.writestr('../escape.txt',b'bad')
    malicious=root/'bad-audit.json'
    malicious.write_text(json.dumps({'archives':[{'name':'bad.zip','sha256':file_hash(root/'bad.zip')}]}))
    with pytest.raises(ValueError,match='Unsafe'):
        extract(root,root/'extracted',malicious)
    assert not (root/'escape.txt').exists()


def test_exclusion_preview_uses_filtered_pixels_without_changing_source(service):
    base, app = service
    key = 'rec_test_gray'
    archive = app.root / 'part.zip'
    original = archive.read_bytes()
    before = app.frame(key, 0, 'overlay', 'fast')
    regions = [[.3, .15, .7, .85]]
    request = Request(base+'/api/exclusions/'+key, data=json.dumps({'regions': regions}).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(request) as response:
        detail = json.load(response)
    assert detail['preview_override'] and detail['preprocessing']['exclude_regions'] == regions
    assert app.pre.get('exclude_regions', []) == []
    geometry = app.geometry(key, 0)
    assert not (geometry['mask'] & ~geometry['allowed']).any()
    assert np.unique(geometry['gray'][~geometry['allowed']]).tolist() == [30]
    inspection = app.inspect(key, 0)
    assert inspection['excluded_pixels'] > 0
    assert inspection['mask_pixels_in_excluded_regions'] == 0
    for stage in ['exclusions', 'detector_input', 'overlay']:
        assert Image.open(io.BytesIO(app.frame(key, 0, stage, 'fast'))).width > 0
    assert app.frame(key, 0, 'overlay', 'fast') != before
    assert archive.read_bytes() == original
    request.data = json.dumps({'regions': None}).encode()
    with urlopen(request) as response:
        assert not json.load(response)['preview_override']
    assert app.frame(key, 0, 'overlay', 'fast') == before


@pytest.mark.parametrize('regions', [[[.8, 0, .2, 1]], [[0, 0, 1, 1]], [[0, 0, 2, 1]], 'bad'])
def test_preview_rejects_invalid_rectangles(service, regions):
    base, app = service
    request = Request(base+'/api/exclusions/rec_test_gray', data=json.dumps({'regions': regions}).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400
    assert not app.preview_regions
