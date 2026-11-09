"""Extract audited ZIPs once, with verified per-archive directories and resumable files."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

import _bootstrap  # noqa: F401
from thermal_gait.utils import file_hash, atomic_json


def destination(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe archive member')
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Archive member escapes destination')
    return path


def extract(data_root, out, audit_path):
    audit = json.loads(audit_path.read_text())
    archives = audit['archives']
    if not archives or any(not a.get('sha256') for a in archives):
        raise ValueError('A full-hash audit with archive SHA256 values is required')
    out.mkdir(parents=True, exist_ok=True)
    state_dir = out / '.extraction'
    state_dir.mkdir(exist_ok=True)
    lock = state_dir / 'running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        for number, a in enumerate(archives, 1):
            name = a['name']
            if PurePosixPath(name).name != name or not name.endswith('.zip'):
                raise ValueError('Invalid archive name')
            source = destination(data_root, name)
            target = destination(out, name)
            manifest_path = state_dir / (name + '.json')
            saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            if saved and saved['archive_sha256'] != a['sha256']:
                raise ValueError('Archive changed; use a new extraction root')
            known = saved.get('files', {})
            if saved.get('complete'):
                if a.get('files') is not None and len(known) != a['files']:
                    raise ValueError('Extraction inventory is incomplete: ' + name)
                missing = []
                for member, entry in known.items():
                    path = destination(target, member)
                    if not path.is_file():
                        missing.append(member)
                    elif path.stat().st_size != entry['size'] or file_hash(path) != entry['sha256']:
                        raise ValueError('Existing extracted file differs; refusing overwrite: ' + str(path))
                if not missing:
                    atomic_json(manifest_path, {**saved, 'archive': a})
                    print(f'[{number}/{len(archives)}] {name}: extracted files verified, ZIP not needed', flush=True)
                    continue
            if not source.is_file():
                raise FileNotFoundError('Missing extracted files/catalog and no ZIP fallback: ' + name)
            if file_hash(source) != a['sha256']:
                raise ValueError('Archive does not match audit: ' + name)
            with zipfile.ZipFile(source) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if len({i.filename for i in infos}) != len(infos):
                    raise ValueError('Duplicate paths within archive')
                def save(complete):
                    atomic_json(manifest_path, {'archive_sha256': a['sha256'], 'archive': a,
                        'member_order': [i.filename for i in infos], 'complete': complete, 'files': known})
                for info in infos:
                    destination(target, info.filename)
                    if stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError('Symlink member not allowed')
                required = sum(i.file_size for i in infos if not destination(target, i.filename).exists())
                if shutil.disk_usage(out).free < required + 256 * 1024**2:
                    raise ValueError('Insufficient free disk space for ' + name)
                print(f'[{number}/{len(archives)}] {name}: {len(infos)} files', flush=True)
                for i, info in enumerate(infos):
                    path = destination(target, info.filename)
                    prior = known.get(info.filename)
                    if path.exists() and prior and file_hash(path) == prior['sha256']:
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fd, temporary = tempfile.mkstemp(prefix='.extract-', dir=path.parent)
                    try:
                        with os.fdopen(fd, 'wb') as output, z.open(info) as input_stream:
                            shutil.copyfileobj(input_stream, output, 1024*1024)  # ZIP CRC checked at EOF
                        digest = file_hash(temporary)
                        if path.exists():
                            if file_hash(path) != digest:
                                raise ValueError('Existing extracted file differs; refusing overwrite: ' + str(path))
                        else:
                            os.link(temporary, path)  # Atomic creation; never replace a concurrent file.
                        known[info.filename] = {'size': info.file_size, 'sha256': digest}
                    finally:
                        Path(temporary).unlink(missing_ok=True)
                    if (i + 1) % 1000 == 0:
                        save(False)
                save(True)
    finally:
        lock.unlink(missing_ok=True)
    print(f'Extraction verified. Set EXTRACTED_ROOT="{out}"', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('DATA_ROOT', Path.home()/'gait-zips')))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    args = p.parse_args()
    extract(args.data_root.expanduser(), args.out.expanduser(), args.audit.expanduser())


if __name__ == '__main__':
    main()
