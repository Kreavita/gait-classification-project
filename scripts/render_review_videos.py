"""Render local browser previews of selected audited videos on Coder (CPU only).

The indoor-multi-name selector is a filename heuristic, not an identity decision.
Requires ffmpeg and ffprobe on PATH; never changes source archives or manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import zipfile
import sys


def select_videos(audit, selection=None):
    assets = [x for x in audit['assets'] if x['kind'] == 'original_video']
    if selection is not None:
        wanted = {(x['archive'], x['path']) for x in selection}
        assets = [x for x in assets if (x['archive'], x['path']) in wanted]
        if {(x['archive'], x['path']) for x in assets} != wanted:
            raise ValueError('Selection contains videos absent from the audit')
    else:
        selected = []
        for asset in assets:
            path = PurePosixPath(asset['path'])
            match = re.fullmatch(r'(.+)_(normal|bag|speed|fast)', path.stem, re.I)
            if 'indoors_squash_court' in path.parts and match and '_' in match[1]:
                selected.append(asset)
        assets = selected
    if not assets:
        raise ValueError('No matching original videos in audit')
    return sorted(assets, key=lambda x: (x['archive'], x['path']))


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format',
                             '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def render(data_root, audit_path, out, selection=None):
    for tool in ('ffmpeg', 'ffprobe'):
        if not shutil.which(tool):
            raise ValueError(f'{tool} is missing. Install FFmpeg on Coder first.')
    audit = json.loads(audit_path.read_text())
    assets = select_videos(audit, selection)
    # Preflight before creating output. The audit cannot escape DATA_ROOT.
    for asset in assets:
        for value in (asset['archive'], asset['path']):
            path = PurePosixPath(value)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe archive/member path')
        archive_path = (data_root / asset['archive']).resolve()
        if not archive_path.is_relative_to(data_root.resolve()):
            raise ValueError('Archive outside DATA_ROOT')
        with zipfile.ZipFile(archive_path) as archive:
            archive.getinfo(asset['path'])
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'status': 'running', 'audit_sha256': hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                'selection_is_identity_proof': False, 'videos': []}
    manifest_path = out / 'review_manifest.json'

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    save()
    try:
        for index, asset in enumerate(assets, 1):
            filename = f'video_{index:02d}.mp4'
            print(f'[{index}/{len(assets)}] Rendering {PurePosixPath(asset["path"]).name}', flush=True)
            with tempfile.TemporaryDirectory(prefix='.source-', dir=out) as temporary:
                source = Path(temporary) / ('source' + PurePosixPath(asset['path']).suffix)
                digest = hashlib.sha256()
                with zipfile.ZipFile(data_root / asset['archive']) as archive:
                    with archive.open(asset['path']) as reader, source.open('xb') as writer:
                        while chunk := reader.read(1024 * 1024):
                            digest.update(chunk)
                            writer.write(chunk)
                source_probe = probe(source)
                subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                                '-i', str(source), '-map', '0:v:0', '-an',
                                '-vf', r'scale=trunc(min(960\,iw)/2)*2:-2',
                                '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / filename)], check=True)
                output_probe = probe(out / filename)
                manifest['videos'].append({**asset, 'preview': filename,
                                           'source_sha256': digest.hexdigest(),
                                           'source_probe': source_probe, 'preview_probe': output_probe})
                save()
        cards = []
        for video in manifest['videos']:
            title = html.escape(PurePosixPath(video['path']).name)
            cards.append(f'<section><h2>{title}</h2><video controls preload="metadata" '
                         f'src="{video["preview"]}"></video><p><a href="{video["preview"]}" download>'
                         'Download preview</a></p></section>')
        (out / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Dataset video review</title><style>body{font:16px system-ui;max-width:1000px;'
            'margin:2rem auto;padding:1rem}video{width:100%;max-height:75vh;background:#111}'
            'section{margin:3rem 0}h2{overflow-wrap:anywhere}</style>'
            '<h1>Dataset video review</h1><p>Full-length, resized H.264 previews without audio. '
            'Filename selection does not establish who or how many people appear. '
            'These previews are for inspection, not training inputs.</p>' + ''.join(cards) + '</html>')
        manifest['status'] = 'complete'
        save()
    except BaseException:
        manifest['status'] = 'failed'
        save()
        raise
    print(f'Open {out / "index.html"}', flush=True)


def main():
    if '--serve' in sys.argv[1:]:
        import _bootstrap  # noqa: F401
        from thermal_gait.explorer.server import main as serve
        serve([arg for arg in sys.argv[1:] if arg != '--serve'])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New directory; never overwrite a previous review')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--indoor-multi-name', action='store_true')
    group.add_argument('--selection', type=Path, help='JSON list of exact archive/path objects')
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text()) if args.selection else None
    try:
        render(args.data_root.expanduser(), args.audit.expanduser(), args.out.expanduser(), selection)
    except (ValueError, OSError, zipfile.BadZipFile, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Review rendering failed: {error}\n')


if __name__ == '__main__':
    main()
