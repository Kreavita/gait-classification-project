"""Local read-only explorer: no bulk extraction, training or manifest modification."""
from __future__ import annotations

import argparse
from collections import OrderedDict, Counter
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import threading
import time
from urllib.parse import urlsplit, parse_qs
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from thermal_gait.data.audit import FrameReader
from thermal_gait.data.prepare import preprocess_frame, representation_starts, preprocessing_version, BACKGROUND_VERSION
from thermal_gait.data.temporal import TemporalSequence
from thermal_gait.evaluation.speed import foreground_geometry
from thermal_gait.utils import load_config, file_hash
from thermal_gait.data.storage import open_source

WEB = Path(__file__).parent / 'web'
STAGES = ('raw', 'exclusions', 'detector_input', 'overlay', 'live_thermal', 'live_silhouette', 'live_context', 'live_background', 'live_difference',
          'cached_thermal', 'cached_silhouette', 'cached_context')
PRESETS = {'fast': (360, 65), 'balanced': (640, 82), 'detail': (960, 92)}


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or '..' in name.parts or '\\' in relative:
        raise ValueError('Unsafe dataset path')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Path outside configured dataset directory')
    return path


def read_json(path, default=None):
    return json.loads(path.read_text()) if path and path.exists() else default


def inventory_path(override, work_root, manifest_root):
    if override is not None:
        return override.expanduser().resolve()
    if manifest_root:
        return (Path(manifest_root).expanduser() / 'inventory.json').resolve()
    candidates = [work_root.expanduser().resolve() / name / 'inventory.json'
                  for name in ('manifests_full_v2', 'manifests', 'audit_labels_v1')]
    existing = [path for path in candidates if path.is_file()]
    if len(existing) == 1:
        return existing[0]
    if existing:
        raise ValueError('Multiple inventories found. Select the run with --inventory PATH: '
                         + ', '.join(map(str, existing)))
    raise ValueError('No inventory found. Checked ' + ', '.join(map(str, candidates))
                     + '. Load the project .env or pass --inventory PATH to the audited recording inventory.')


class Explorer:
    def __init__(self, data_root, inventory, audit=None, cache_root=None, preprocessing=None):
        self.root = Path(data_root).resolve()
        self.cache_root = Path(cache_root).resolve() if cache_root else None
        inventory = Path(inventory)
        if not inventory.is_file():
            raise ValueError(f'Inventory file missing: {inventory}. Check MANIFEST_ROOT or pass --inventory PATH.')
        try:
            self.inventory = read_json(inventory)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid inventory JSON at {inventory}: {exc.msg}') from exc
        if not isinstance(self.inventory, dict) or not isinstance(self.inventory.get('recordings'), list):
            raise ValueError(f'{inventory} must contain a recordings list from the dataset audit.')
        if not self.inventory['recordings']:
            raise ValueError(f'Inventory contains zero recordings: {inventory}. Check the audited data root and its audit.json.')
        self.rows = {r['sequence_id']: r for r in self.inventory['recordings']}
        self.audit = read_json(Path(audit) if audit else Path(inventory).with_name('audit.json'), {})
        self.pre = preprocessing or {'mode': 'retain_v3', 'work_width': 360}
        metadata = read_json(self.cache_root / 'preprocessing.json' if self.cache_root else None, {})
        self.pre = metadata.get('config', self.pre)
        self.version = metadata.get('version', 'live configuration; no prepared cache')
        self.prepared = {}
        manifest = read_json(self.cache_root / 'split_manifest.json' if self.cache_root else None, {})
        if manifest.get('inventory_sha256') and manifest['inventory_sha256'] != file_hash(inventory):
            raise ValueError('Prepared cache and inventory differ; choose matching paths')
        self.prepared.update({r['sequence_id']: r for r in manifest.get('recordings', [])})
        # Partial preparation can be explored even before a successful split.
        if self.cache_root:
            for p in self.cache_root.glob('rec_*.json'):
                r = read_json(p, {})
                if r.get('sequence_id') in self.rows and r.get('cache_path'):
                    source = self.rows[r['sequence_id']]
                    if r.get('content_fingerprint') != source.get('content_fingerprint'):
                        raise ValueError('Prepared recording and inventory content differ')
                    self.prepared.setdefault(r['sequence_id'], r)
        self.rejected = {r['sequence_id']: r for r in manifest.get('rejected', [])}
        diagnostics = read_json(self.cache_root / 'preparation_diagnostics.json' if self.cache_root else None, {})
        self.rejected.update({r['sequence_id']: r for r in diagnostics.get('rejected', [])})
        self.assets = {}
        for a in self.audit.get('assets', []):
            if a['kind'] == 'original_video':
                key = hashlib.sha256((str(a.get('archive')) + '|' + a['path']).encode()).hexdigest()[:20]
                self.assets[key] = a
        self.arrays, self.jpeg = OrderedDict(), OrderedDict()
        self.temporal = OrderedDict()
        self.preview_regions = {}
        self.preview_revision = 0
        self.lock = threading.RLock()
        self.media_slots = threading.BoundedSemaphore(4)
        self.transcodes = threading.BoundedSemaphore(2)
        self.reader = FrameReader(self.root)
        self.records = [self.summary(r) for r in self.rows.values()]

    def summary(self, r):
        p = self.prepared.get(r['sequence_id'])
        return {**{k: r.get(k) for k in ('sequence_id', 'person_id', 'source_recording_id',
                                       'environment', 'condition', 'representation', 'num_frames')},
                'label': r.get('recording_key', r['sequence_id']),
                'prepared_frames': len(p['frame_indices']) if p else 0,
                'split': p.get('split') if p else None,
                'status': 'excluded' if r['sequence_id'] in self.rejected else 'prepared' if p else 'raw only'}

    def catalog(self):
        assets = []
        for key, a in self.assets.items():
            match = re.search(r'[_ -](normal|bag|speed|fast)$', PurePosixPath(a['path']).stem, re.I)
            condition = match.group(1).lower() if match else 'unknown'
            assets.append({'id': key, 'label': PurePosixPath(a['path']).name,
                           'environment': 'indoor' if 'indoors_' in a['path'] else 'outdoor' if 'outdoors_' in a['path'] else 'unknown',
                           'condition': 'fast' if condition == 'speed' else condition})
        return {'recordings': self.records, 'videos': assets, 'version': self.version,
                'ffmpeg': bool(shutil.which('ffmpeg')), 'stages': STAGES,
                'persons': len({r['person_id'] for r in self.records}),
                'auxiliary_assets': dict(Counter(a['kind'] for a in self.audit.get('assets', [])))}

    def detail(self, key):
        r, p = self.rows[key], self.prepared.get(key)
        return {**self.summary(r), 'indices': [f['index'] for f in r['frames']],
                'cached_indices': p.get('frame_indices', []) if p else [],
                'mask_indices': p.get('mask_valid_indices', p['frame_indices']) if p else [],
                'quality_flags': r.get('quality_flags', []), 'exclusion': self.rejected.get(key),
                'preprocessing': self.live_config(key), 'version': self.version,
                'preview_override': key in self.preview_regions,
                'eligible_windows_16': {rep: len(representation_starts(p, rep, 16)) if p else None
                                        for rep in ('thermal', 'silhouette', 'context')}}

    def profile(self, person):
        records = [r for r in self.records if r['person_id'] == person]
        if not records:
            raise KeyError(person)
        return {'person_id': person, 'recordings': records,
                'conditions': dict(Counter(r['condition'] for r in records)),
                'environments': sorted({r['environment'] for r in records}),
                'splits': sorted({r['split'] for r in records if r['split']}),
                'identity_note': 'Dataset labels and approved aliases, not visual identity verification. Original videos are not automatically assigned to people.'}

    def validate_ref(self, ref):
        safe_path(self.root, ref['path'])
        if ref.get('archive'):
            safe_path(self.root, ref['archive'])

    def live_config(self, key):
        return {**self.pre, 'exclude_regions': self.preview_regions.get(key, self.pre.get('exclude_regions', []))}

    def set_exclusions(self, key, regions):
        if key not in self.rows:
            raise KeyError(key)
        if regions is not None:
            if not isinstance(regions, list) or len(regions) > 32:
                raise ValueError('Expected at most 32 rectangles')
            for box in regions:
                if (not isinstance(box, list) or len(box) != 4 or
                    any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= 1 for v in box) or
                    box[0] >= box[2] or box[1] >= box[3]):
                    raise ValueError('Each rectangle must be [x0,y0,x1,y1], ordered, between 0 and 1')
            if sum((b[2]-b[0])*(b[3]-b[1]) for b in regions) >= 1:
                raise ValueError('Exclusions must leave image area for detection')
        with self.lock:
            if regions is None:
                self.preview_regions.pop(key, None)
            else:
                self.preview_regions[key] = regions
            self.preview_revision += 1
            self.temporal.pop(key, None)
            self.jpeg.clear()
        return self.detail(key)

    def draw_exclusions(self, picture, cfg, shade=False):
        draw = ImageDraw.Draw(picture, 'RGBA')
        for number, (x0, y0, x1, y1) in enumerate(cfg.get('exclude_regions', []), 1):
            box = (int(x0*picture.width), int(y0*picture.height),
                   min(picture.width-1, int(x1*picture.width)-1), min(picture.height-1, int(y1*picture.height)-1))
            draw.rectangle(box, fill=(255, 163, 55, 65) if shade else None,
                           outline=(255, 163, 55, 255), width=2)
            draw.text((box[0]+2, box[1]+2), str(number), fill=(255, 190, 90, 255))

    def geometry(self, key, position, image=None):
        with self.lock:
            pre = self.live_config(key)
            if preprocessing_version(pre) != BACKGROUND_VERSION:
                return foreground_geometry(image if image is not None else self.reader.read(self.rows[key]['frames'][position]), pre)
            if key not in self.temporal:
                # Background statistics and one last frame only; no raw sequence cache.
                while len(self.temporal) >= 2:
                    self.temporal.popitem(last=False)
                self.temporal[key] = TemporalSequence(self.reader, self.rows[key]['frames'], pre)
            self.temporal.move_to_end(key)
            return self.temporal[key].at(position)

    @contextmanager
    def member(self, asset):
        self.validate_ref(asset)
        with open_source(self.root, asset) as source:
            yield source

    def cached_array(self, p, stage):
        path = safe_path(self.cache_root, p['cache_path'])
        key = (str(path), path.stat().st_mtime_ns, stage)
        with self.lock:
            if key in self.arrays:
                self.arrays.move_to_end(key)
                return self.arrays[key]
            with np.load(path, allow_pickle=False) as data:
                a = data[stage].copy()
            # Bound shared decompressed arrays. Active requests can hold their own reference.
            while self.arrays and sum(v.nbytes for v in self.arrays.values()) + a.nbytes > 128 * 1024**2:
                self.arrays.popitem(last=False)
            if a.nbytes <= 128 * 1024**2:
                self.arrays[key] = a
            return a

    def frame(self, key, position, stage, preset):
        if stage not in STAGES or preset not in PRESETS:
            raise ValueError('Unknown stage or preset')
        r = self.rows[key]
        if not 0 <= position < len(r['frames']):
            raise ValueError('Frame position outside recording')
        pre = self.live_config(key)
        cache_key = (key, position, stage, preset, self.preview_revision)
        with self.lock:
            if cache_key in self.jpeg:
                self.jpeg.move_to_end(cache_key)
                return self.jpeg[cache_key]
        ref = r['frames'][position]
        self.validate_ref(ref)
        note = f"frame {ref['index']}"
        if key in self.preview_regions:
            note += ' | SAVED CACHE (original settings)' if stage.startswith('cached_') else ' | PREVIEW SETTINGS ONLY'
        if stage.startswith('cached_'):
            p = self.prepared.get(key)
            if not p:
                raise ValueError('No prepared cache for this recording')
            index = ref['index']
            if index not in p['frame_indices']:
                picture = Image.new('RGB', (640, 360), '#202631')
                note += ' | NOT RETAINED IN CACHE'
            else:
                rep = stage.removeprefix('cached_')
                picture = Image.fromarray(self.cached_array(p, rep)[p['frame_indices'].index(index)]).convert('RGB')
                if rep in {'silhouette', 'context'} and index not in p.get('mask_valid_indices', p['frame_indices']):
                    note += ' | NO VALID MASK (not a training input)'
        else:
            with self.lock:
                picture = self.reader.read(ref)
            if stage == 'exclusions':
                self.draw_exclusions(picture, pre, shade=True)
                note += ' | orange: excluded regions on source'
            elif stage == 'detector_input':
                g = self.geometry(key, position, picture)
                picture = Image.fromarray(g['gray']).convert('RGB')
                note += ' | exact working image; labels replaced inside exclusions'
            elif stage in {'live_background', 'live_difference'}:
                geometry = self.geometry(key, position, picture)
                field = 'background_image' if stage == 'live_background' else 'difference'
                if field not in geometry:
                    raise ValueError('Background/difference views require background_v4')
                values = geometry[field]
                if field == 'difference':
                    values = np.minimum(values.astype(np.uint16)*4, 255).astype(np.uint8)
                picture = Image.fromarray(values).convert('RGB')
                note += ' | background-v4' + (' difference x4' if field == 'difference' else ' offline temporal median')
            elif stage.startswith('live_'):
                geometry = self.geometry(key, position, picture) if preprocessing_version(self.pre) == BACKGROUND_VERSION else None
                result, reason = preprocess_frame(picture, pre, geometry)
                if result is None:
                    picture = Image.new('RGB', (640, 360), '#202631')
                    note += ' | ' + str(reason)
                else:
                    picture = Image.fromarray(result[stage.removeprefix('live_')]).convert('RGB')
                    note += ' | ' + str(reason or 'detected')
            elif stage == 'overlay':
                try:
                    geometry = self.geometry(key, position, picture)
                    # Render on the actual detector input, not the unfiltered original.
                    picture = Image.fromarray(geometry['gray']).convert('RGB')
                    ys, xs = np.where(geometry['mask'])
                    if len(xs):
                        # Display the selected mask itself, in addition to its bounding box.
                        mask = Image.fromarray((geometry['mask']*255).astype(np.uint8)).resize(picture.size, Image.Resampling.NEAREST)
                        tinted = Image.blend(picture, Image.new('RGB', picture.size, '#45f0bb'), .35)
                        picture = Image.composite(tinted, picture, mask)
                        sx, sy = 1, 1
                        box = (xs.min()*sx, ys.min()*sy, (xs.max()+1)*sx, (ys.max()+1)*sy)
                        ImageDraw.Draw(picture).rectangle(box, outline='#45f0bb', width=max(2, picture.width//250))
                        note += ' | recomputed detection (not ground truth)'
                    else:
                        note += ' | NO DETECTION'
                    self.draw_exclusions(picture, pre)
                    note += ' | orange: excluded; green: accepted mask'
                except ValueError as exc:
                    note += ' | ' + str(exc)
        width, quality = PRESETS[preset]
        picture.thumbnail((width, width))
        # A separate caption strip preserves all image pixels and keeps small masks readable.
        canvas = Image.new('RGB', (max(360, picture.width), picture.height + 26), '#121925')
        canvas.paste(picture, ((canvas.width-picture.width)//2, 0))
        ImageDraw.Draw(canvas).text((6, picture.height + 6), note, fill='white')
        output = io.BytesIO()
        canvas.save(output, 'JPEG', quality=quality)
        value = output.getvalue()
        with self.lock:
            self.jpeg[cache_key] = value
            while sum(map(len, self.jpeg.values())) > 24 * 1024**2:
                self.jpeg.popitem(last=False)
        return value

    def inspect(self, key, position):
        row = self.rows[key]
        if not 0 <= position < len(row['frames']):
            raise ValueError('Frame outside recording')
        ref = row['frames'][position]
        self.validate_ref(ref)
        with self.lock:
            image = self.reader.read(ref)
        cached = self.prepared.get(key)
        result = {'frame_index': ref['index'], 'cached': bool(cached and ref['index'] in cached['frame_indices']),
                  'source_size': list(image.size),
                  'exclude_regions': self.live_config(key).get('exclude_regions', []),
                  'preview_override': key in self.preview_regions,
                  'cached_mask_valid': bool(cached and ref['index'] in cached.get('mask_valid_indices', cached['frame_indices'])),
                  'box_source': 'recomputed heuristic, not stored annotation / not ground truth'}
        try:
            g = self.geometry(key, position, image)
            ys, xs = np.where(g['mask'])
            result.update(detection=bool(len(xs)), reason=g.get('quality_flag', 'legacy foreground'),
                          detector_size=[int(g['gray'].shape[1]), int(g['gray'].shape[0])],
                          excluded_pixels=int((~g['allowed']).sum()),
                          mask_pixels_in_excluded_regions=int((g['mask'] & ~g['allowed']).sum()),
                          image_contrast=int(np.ptp(g['gray'][g['allowed']])),
                          mask_area_fraction=float(g['mask'].mean()))
            if 'candidate_count' in g:
                result.update(candidate_count=g['candidate_count'], changed_fraction=g['changed_fraction'],
                              exposure_offset=g['exposure_offset'], uses_future_frames=True,
                              background_estimation=g['background_estimation'])
            result['bbox_source_pixels'] = ([float(xs.min()*g['scale'][0]), float(ys.min()*g['scale'][1]),
                                             float((xs.max()+1)*g['scale'][0]), float((ys.max()+1)*g['scale'][1])]
                                            if len(xs) else None)
        except ValueError as exc:
            result.update(detection=False, reason=str(exc), bbox_source_pixels=None)
        return result


def byte_range(header, size):
    if not header:
        return 0, size - 1, False
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()):
        raise ValueError('Single byte range required')
    start, end = match.groups()
    if not start:
        if int(end) <= 0:
            raise ValueError('Invalid suffix range')
        start, end = max(0, size-int(end)), size-1
    else:
        start, end = int(start), min(int(end), size-1) if end else size-1
    if start >= size or start > end:
        raise ValueError('Unsatisfiable range')
    return start, end, True


class Server(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, app):
        self.app = app
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        route = urlsplit(self.path).path.strip('/').split('/')
        if len(route) != 3 or route[:2] != ['api', 'exclusions']:
            return self.send({'error': 'Not found'}, status=404)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8192:
                raise ValueError('Invalid request size')
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or 'regions' not in payload:
                raise ValueError('Expected a regions field; null resets the preview')
            return self.send(self.server.app.set_exclusions(route[2], payload['regions']))
        except KeyError:
            return self.send({'error': 'Unknown recording'}, status=404)
        except (ValueError, TypeError):
            return self.send({'error': 'Invalid exclusions: use ordered [x0,y0,x1,y1] rectangles between 0 and 1'}, status=400)

    def log_message(self, *args):
        pass  # Avoid logging original names and per-frame requests.

    def send(self, body, kind='application/json', status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        app = self.server.app
        parsed = urlsplit(self.path)
        route = parsed.path.strip('/').split('/')
        q = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
        try:
            if parsed.path in ('/', '/app.js', '/style.css'):
                name = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}[parsed.path]
                return self.send((WEB / name).read_bytes(), mimetypes.guess_type(name)[0])
            if route == ['api', 'catalog']:
                return self.send(app.catalog())
            if len(route) == 3 and route[:2] == ['api', 'recordings']:
                return self.send(app.detail(route[2]))
            if len(route) == 3 and route[:2] == ['api', 'people']:
                return self.send(app.profile(route[2]))
            if len(route) == 3 and route[:2] == ['api', 'inspection']:
                return self.send(app.inspect(route[2], int(q.get('position', 0))))
            if len(route) == 3 and route[:2] == ['api', 'frames']:
                if not app.media_slots.acquire(blocking=False):
                    return self.send({'error': 'Preview busy; try again'}, status=429)
                try:
                    return self.send(app.frame(route[2], int(q.get('position', 0)), q.get('stage', 'raw'),
                                               q.get('preset', 'balanced')), 'image/jpeg')
                finally:
                    app.media_slots.release()
            if len(route) == 4 and route[:2] == ['api', 'videos']:
                asset = app.assets[route[2]]
                if route[3] == 'source':
                    return self.video_source(asset)
                if route[3] == 'preview':
                    return self.video_preview(route[2], q)
            return self.send({'error': 'Not found'}, status=404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except KeyError:
            self.send({'error': 'Unknown recording, person or asset'}, status=404)
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            self.send({'error': str(exc)}, status=400)

    def video_source(self, asset):
        app = self.server.app
        if not app.media_slots.acquire(blocking=False):
            return self.send({'error': 'Preview busy; try again'}, status=429)
        try:
            with app.member(asset) as (stream, size):
                try:
                    start, end, partial = byte_range(self.headers.get('Range'), size)
                except ValueError:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                self.send_response(206 if partial else 200)
                self.send_header('Content-Type', mimetypes.guess_type(asset['path'])[0] or 'application/octet-stream')
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Content-Length', str(end-start+1))
                if partial:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.end_headers()
                if self.command == 'HEAD':
                    return
                stream.seek(start)
                remaining = end-start+1
                while remaining:
                    chunk = stream.read(min(256*1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        finally:
            app.media_slots.release()

    def video_preview(self, key, q):
        app = self.server.app
        if not shutil.which('ffmpeg'):
            return self.send({'error': 'Install ffmpeg for transcoded previews'}, status=503)
        if self.command == 'HEAD':
            return self.send(b'', 'multipart/x-mixed-replace; boundary=ffmpeg')
        if not app.transcodes.acquire(blocking=False):
            return self.send({'error': 'Two previews already active'}, status=429)
        process = None
        timer = None
        try:
            preset = q.get('preset', 'fast')
            if preset not in PRESETS:
                raise ValueError('Unknown preset')
            start = float(q.get('start', 0))
            if not 0 <= start <= 24*3600:
                raise ValueError('Invalid video start time')
            url = f'http://127.0.0.1:{self.server.server_port}/api/videos/{key}/source'
            process = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-rw_timeout', '15000000',
                '-ss', str(start), '-i', url, '-t', '120', '-an', '-vf', f'fps=8,scale={PRESETS[preset][0]}:-2',
                '-threads', '1', '-c:v', 'mjpeg', '-q:v', '7' if preset == 'fast' else '3',
                '-f', 'mpjpeg', 'pipe:1'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            timer = threading.Timer(150, process.kill)
            timer.daemon = True
            timer.start()
            first = process.stdout.read1(64*1024)
            if not first:
                return self.send({'error': 'FFmpeg could not decode this video; try native playback'}, status=422)
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=ffmpeg')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(first)
            while chunk := process.stdout.read1(64*1024):
                self.wfile.write(chunk)
                self.wfile.flush()
        finally:
            if timer:
                timer.cancel()
            if process:
                if process.poll() is None:
                    process.kill()
                process.wait()
                process.stdout.close()
            app.transcodes.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path(os.environ.get('WORK_ROOT', Path.home() / 'gait-work'))
    parser.add_argument('--data-root', type=Path, default=Path(os.environ.get('DATA_ROOT', Path.home() / 'gait-zips')))
    parser.add_argument('--inventory', type=Path, help='Audited recording inventory (overrides MANIFEST_ROOT)')
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--cache-root', type=Path, default=Path(os.environ['CACHE_ROOT']) if os.environ.get('CACHE_ROOT') else None)
    parser.add_argument('--data-config', default='configs/data_full.yaml')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)
    pre = load_config(args.data_config)['preprocessing']
    try:
        inventory = inventory_path(args.inventory, work, os.environ.get('MANIFEST_ROOT'))
        app = Explorer(args.data_root.expanduser(), inventory, args.audit,
                       args.cache_root.expanduser() if args.cache_root else None, pre)
    except ValueError as error:
        parser.exit(2, f'Dataset explorer: {error}\n')
    server = Server((args.host, args.port), app)
    print(f'Inventory: {inventory} ({len(app.rows)} recordings)', flush=True)
    print(f'Dataset explorer: http://{args.host}:{server.server_port} — read-only; stop with Ctrl-C', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.reader.close()


if __name__ == '__main__':
    main()
