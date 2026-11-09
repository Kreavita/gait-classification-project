import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

spec = importlib.util.spec_from_file_location('review', Path(__file__).resolve().parents[1] / 'scripts/render_review_videos.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_selector_is_narrow_and_does_not_assume_identity():
    names = ['First_Second_normal.mp4', 'Single_normal.mp4', 'Unlabeled.mp4']
    assets = [dict(kind='original_video', archive='part.zip',
                   path='original_data/indoors_squash_court/' + name) for name in names]
    assets.append(dict(kind='original_video', archive='part.zip',
                       path='original_data/outdoors_tennis_playground/First_Second_normal.mp4'))
    assert review.select_videos({'assets': assets}) == [assets[0]]
    with pytest.raises(ValueError, match='absent'):
        review.select_videos({'assets': assets}, [{'archive': 'part.zip', 'path': 'missing'}])


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg not installed')
def test_synthetic_video_preview_preserves_archive_and_refuses_overwrite(tmp_path, monkeypatch):
    source = tmp_path / 'source.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=128x96:r=10',
                    '-t', '0.5', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(source)], check=True)
    asset = dict(kind='original_video', archive='part.zip',
                 path='original_data/indoors_squash_court/First_Second_normal.mp4')
    archive_path = tmp_path / 'part.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(source, asset['path'])
    before = archive_path.read_bytes()
    audit = tmp_path / 'audit.json'
    audit.write_text(json.dumps({'assets': [asset]}))
    out = tmp_path / 'review'
    review.render(tmp_path, audit, out)
    manifest = json.loads((out / 'review_manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert manifest['videos'][0]['preview_probe']['streams'][0]['codec_name'] == 'h264'
    assert 'video_01.mp4' in (out / 'index.html').read_text()
    assert not list(out.glob('.source-*'))
    assert archive_path.read_bytes() == before
    with pytest.raises(FileExistsError):
        review.render(tmp_path, audit, out)
    extracted = tmp_path / 'extracted'
    primary = extracted / asset['archive'] / asset['path']
    primary.parent.mkdir(parents=True)
    primary.write_bytes(source.read_bytes())
    monkeypatch.setenv('EXTRACTED_ROOT', str(extracted))
    archive_path.unlink()
    def no_temporary_copy(*args, **kwargs):
        raise AssertionError('Already extracted videos must be read directly')
    monkeypatch.setattr(review.tempfile, 'TemporaryDirectory', no_temporary_copy)
    review.render(tmp_path, audit, tmp_path / 'review_primary')
    assert primary.read_bytes() == source.read_bytes()
