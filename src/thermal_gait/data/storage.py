"""Primary extracted files, optional ZIP fallback; no ZIP-content cache."""
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import re
import zipfile


def within(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe source path')
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Source path escapes root')
    return path


def extracted_root(root, explicit=None):
    chosen = explicit or os.environ.get('EXTRACTED_ROOT')
    if chosen:
        return Path(chosen).expanduser().resolve()
    root = Path(root).resolve()
    return root if (root / '.extraction').is_dir() else None


def disk_source(root, ref, extracted=None):
    within(root, ref['path'])
    if not ref.get('archive'):
        return within(root, ref['path'])
    within(root, ref['archive'])
    primary = extracted_root(root, extracted)
    if primary:
        path = within(primary, ref['archive'] + '/' + ref['path'])
        if path.is_file():
            return path
    return None


def source_exists(root, ref):
    path = disk_source(root, ref)
    return path.is_file() if path else within(root, ref['archive']).is_file()


@contextmanager
def open_source(root, ref, extracted=None):
    path = disk_source(root, ref, extracted)
    if path:
        with path.open('rb') as stream:
            yield stream, path.stat().st_size
    else:
        # Only a missing primary file may use fallback. Corruption is never hidden.
        with zipfile.ZipFile(within(root, ref['archive'])) as archive:
            info = archive.getinfo(ref['path'])
            with archive.open(info) as stream:
                yield stream, info.file_size


def extraction_catalog(root):
    if root is None:
        return {}
    result = {}
    for p in sorted((root / '.extraction').glob('*.zip.json')):
        name = p.name[:-5]
        within(root, name)
        state = json.loads(p.read_text())
        if not re.fullmatch('[a-f0-9]{64}', state.get('archive_sha256', '')):
            raise ValueError('Invalid extraction provenance: ' + name)
        if not isinstance(state.get('files'), dict):
            raise ValueError('Missing extracted-file inventory: ' + name)
        for member, value in state['files'].items():
            within(root, name + '/' + member)
            if not re.fullmatch('[a-f0-9]{64}', value.get('sha256', '')) or not isinstance(value.get('size'), int) or value['size'] < 0:
                raise ValueError('Invalid extracted-file checksum/size')
        result[name] = state
    return result
