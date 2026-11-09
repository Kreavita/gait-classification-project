"""Audit ZIP shards or extracted frames without extracting the full dataset."""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import os
import re
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from PIL import Image

from thermal_gait.utils import atomic_json, file_hash, object_hash
from thermal_gait.data.storage import open_source, extracted_root, extraction_catalog, within

REPRESENTATIONS = {
    "all_squash_data_gray_frames_1": ("indoor", "gray"),
    "all_squash_data_RGB_frames": ("indoor", "rgb"),
    "all_squash_data_RGB_frames1": ("indoor", "rgb_alt"),
    "all_tennis_data_gray_frames": ("outdoor", "gray"),
    "all_tennis_data_RGB_frames": ("outdoor", "rgb"),
}
CONDITIONS = {"normal": "normal", "bag": "bag", "speed": "fast", "fast": "fast"}


def pseudonym(text, prefix):
    return prefix + hashlib.sha256(text.encode()).hexdigest()[:16]


def parse_frame(path, mappings=None, recording_metadata=None):
    parts = PurePosixPath(path).parts
    if ".." in parts or PurePosixPath(path).is_absolute():
        raise ValueError("Unsafe archive path")
    known = {k.casefold(): v for k, v in (REPRESENTATIONS | (mappings or {})).items()}
    matching = [(i, known[p.casefold()]) for i, p in enumerate(parts) if p.casefold() in known]
    if len(matching) != 1:
        raise ValueError("Unknown representation directory; add an explicit mapping")
    i, (environment, representation) = matching[0]
    if len(parts) != i + 3:
        raise ValueError("Expected representation/recording/frame.jpeg")
    folder, filename = parts[i + 1:]
    recording_key = "/".join(parts[i:-1])
    explicit = (recording_metadata or {}).get(recording_key)
    normalized = " ".join(unicodedata.normalize("NFKC", folder).casefold().split())
    match = re.fullmatch(r"(.+?)[_\s-]+(normal|bag|speed|fast)", normalized)
    if explicit is not None:
        if not isinstance(explicit, dict) or explicit.get("reviewed") is not True:
            raise ValueError("Recording metadata must be reviewed")
        for field in ("subject", "recording", "condition", "environment"):
            if not isinstance(explicit.get(field), str) or not explicit[field].strip():
                raise ValueError("Missing metadata field: " + field)
        person = explicit["subject"].strip()
        condition = CONDITIONS.get(explicit["condition"])
        if not condition or explicit["environment"] != environment:
            raise ValueError("Metadata condition/environment disagrees with supported schema")
        source = pseudonym(environment + "|" + explicit["recording"].strip(), "rec_")
    else:
        if not match:
            raise ValueError("Ambiguous recording name; provide recording metadata")
        person, condition = match.groups()
        condition = CONDITIONS[condition]
        # Collection tags are preserved as recording discriminators, never conditions.
        tag = re.search(r"[-_\s]+(\d+(?:st|nd|rd|th))$", person)
        collection = tag.group(1) if tag else ""
        if tag:
            person = person[:tag.start()].strip()
        if not person:
            raise ValueError("Empty subject label")
        source_key = f"{person}|{environment}|{condition}"
        source = pseudonym(source_key + ("|" + collection if collection else ""), "rec_")
    if not re.fullmatch(r"\d+", PurePosixPath(filename).stem):
        raise ValueError("Frame index must be a nonnegative integer")
    return {
        "person_id": pseudonym(person, "p_"), "recording_id": source,
        "source_recording_id": source, "environment": environment,
        "condition": condition, "representation": representation,
        "frame_index": int(PurePosixPath(filename).stem),
        "recording_key": recording_key, "identity_reviewed": explicit is not None,
    }


def asset_kind(path):
    parts = {p.strip().casefold() for p in PurePosixPath(path).parts}
    suffix = PurePosixPath(path).suffix.casefold()
    if "original_data" in parts and suffix in {".mp4", ".mov"}:
        return "original_video"
    if suffix == ".csv" and any("keypoints" in p for p in parts):
        return "pose_keypoints"
    if parts & {"all_squash_gray_frames_cut", "all_tennis_data_gray_frames_cut"}:
        return "provided_crop_split"
    if "all_squash_data_rgb_frames_pose" in parts:
        return "pose_overlay"
    if suffix in {".pdf", ".txt", ".md"} or "__macosx" in parts or suffix == ".ds_store":
        return "documentation_or_sidecar"
    return None


class FrameReader:
    def __init__(self, root, extracted_root=None):
        self.root = Path(root)
        extracted_root = extracted_root or os.environ.get('EXTRACTED_ROOT')
        self.extracted_root = Path(extracted_root).expanduser().resolve() if extracted_root else None

    def read(self, ref):
        with open_source(self.root, ref, self.extracted_root) as (stream, _):
            data = stream.read()
        fingerprint = ref.get("fingerprint")
        if fingerprint:
            actual = (f"crc32:{zlib.crc32(data):08x}:{len(data)}" if fingerprint.startswith("crc32:")
                      else hashlib.sha256(data).hexdigest())
            if actual != fingerprint:
                raise ValueError("Frame content differs from the audited inventory")
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB").copy()

    def close(self):
        pass  # Source handles are scoped to each fallback read; no archive/content cache.

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def zip_member_hash(archive, info):
    digest = hashlib.sha256()
    with archive.open(info) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def audit(data_root, out_dir, mappings=None, full_hash=False, verify_images=False,
          recording_metadata=None, require_metadata=False, expected_archives=None, label_policy=None):
    # A declared dataset-label protocol is not a claim of visual identity verification.
    aliases = {}
    if label_policy is not None:
        if label_policy.get('schema_version') != 1 or label_policy.get('mode') != 'dataset_labels_with_approved_aliases':
            raise ValueError('Unsupported dataset label policy')
        aliases = label_policy.get('aliases')
        if not isinstance(aliases, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) or
                not re.fullmatch(r'p_[0-9a-f]{16}', k) or not re.fullmatch(r'p_[0-9a-f]{16}', v)
                for k, v in aliases.items()):
            raise ValueError('Alias policy requires pseudonymous subject IDs')
        if set(aliases) & set(aliases.values()):
            raise ValueError('Alias chains/cycles are not allowed')
    root, out = Path(data_root).resolve(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    unknown, archives, duplicates = [], [], 0
    suffixes = collections.Counter()
    assets, recording_templates = [], {}
    zip_paths = sorted(p for p in root.glob('*.zip') if p.is_file())
    primary = extracted_root(root)
    catalogs = extraction_catalog(primary)
    full_hash = full_hash or bool(catalogs)
    source_checks = {'extracted_files': 0, 'zip_members': 0}

    def add(ref, signature):
        nonlocal duplicates
        suffixes[PurePosixPath(ref["path"]).suffix.lower()] += 1
        member_path = PurePosixPath(ref["path"])
        if member_path.is_absolute() or ".." in member_path.parts:
            unknown.append({"path": ref["path"], "reason": "Unsafe archive path"})
            return
        kind = asset_kind(ref["path"])
        if kind:
            assets.append({**ref, "kind": kind})
            return
        if PurePosixPath(ref["path"]).suffix.lower() not in {".jpeg", ".jpg", ".png"}:
            unknown.append({"path": ref["path"], "reason": "unsupported file type"})
            return
        try:
            meta = parse_frame(ref["path"], mappings, recording_metadata)
        except (ValueError, KeyError) as exc:
            unknown.append({"path": ref["path"], "reason": str(exc)})
            return
        if not meta['identity_reviewed'] and meta['person_id'] in aliases:
            meta['original_person_id'] = meta['person_id']
            meta['person_id'] = aliases[meta['person_id']]
            meta['identity_alias_applied'] = True
        recording_templates[meta["recording_key"]] = {
            "subject": meta["person_id"], "recording": meta["source_recording_id"],
            "condition": meta["condition"], "environment": meta["environment"], "reviewed": False}
        key = meta["source_recording_id"] + "_" + meta["representation"]
        index = meta.pop("frame_index")
        if key not in groups:
            groups[key] = {**meta, "frames": {}}
        if any(groups[key][field] != meta[field] for field in
               ("person_id", "condition", "environment", "identity_reviewed")):
            raise ValueError("Conflicting recording metadata: " + key)
        previous = groups[key]["frames"].get(index)
        if previous:
            if previous["fingerprint"] != signature:
                raise ValueError(f"Conflicting duplicate frame in {key}, index={index}")
            duplicates += 1
            return
        groups[key]["frames"][index] = {**ref, "index": index, "fingerprint": signature}

    logical_archives = sorted(set(catalogs) | {p.name for p in zip_paths})
    prior_audit = json.loads((out / 'audit.json').read_text()) if (out / 'audit.json').exists() else {}
    prior_archives = {a['name']: a for a in prior_audit.get('archives', [])}
    if logical_archives:
        for name in logical_archives:
            path = within(root, name)
            state = catalogs.get(name, {})
            if state.get('complete'):
                expected = state['files']
                archive_meta = state.get('archive', prior_archives.get(name, {}))
                if archive_meta and (archive_meta.get('sha256') != state['archive_sha256'] or
                                     archive_meta.get('files', len(expected)) != len(expected)):
                    raise ValueError('Extraction catalog disagrees with archive provenance: ' + name)
                archives.append({'name': name, 'files': len(expected), 'sha256': state['archive_sha256'],
                                 'compressed_bytes': archive_meta.get('compressed_bytes'),
                                 'uncompressed_bytes': sum(v['size'] for v in expected.values())})
                order = state.get('member_order', list(expected))
                if len(order) != len(expected) or set(order) != set(expected):
                    raise ValueError('Extraction member order is incomplete')
                for member in order:
                    spec = expected[member]
                    target = within(primary, name + '/' + member)
                    ref = {'archive': name, 'path': member}
                    if target.is_file():
                        signature = file_hash(target)
                        size = target.stat().st_size
                        source_checks['extracted_files'] += 1
                    else:
                        with open_source(root, ref) as (stream, size):
                            digest = hashlib.sha256()
                            while chunk := stream.read(1024 * 1024):
                                digest.update(chunk)
                            signature = digest.hexdigest()
                        source_checks['zip_members'] += 1
                    if size != spec['size'] or signature != spec['sha256']:
                        raise ValueError('Extracted/fallback file differs from verified provenance: ' + member)
                    add(ref, signature)
                folder = within(primary, name)
                if folder.exists():
                    for extra in folder.rglob('*'):
                        if extra.is_file() and extra.relative_to(folder).as_posix() not in expected:
                            unknown.append({'path': str(extra.relative_to(primary)), 'reason': 'not in extraction inventory'})
                continue
            if not path.is_file():
                raise FileNotFoundError('Incomplete extraction and no ZIP fallback: ' + name)
            with zipfile.ZipFile(path) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                archives.append({
                    "name": path.name, "files": len(infos), "compressed_bytes": path.stat().st_size,
                    "uncompressed_bytes": sum(i.file_size for i in infos),
                    "sha256": file_hash(path) if full_hash else None,
                })
                for info in infos:
                    # CRC inventory is cheap, not a cryptographic duplicate guarantee.
                    signature = (zip_member_hash(z, info) if full_hash
                                 else f"crc32:{info.CRC:08x}:{info.file_size}")
                    source_checks['zip_members'] += 1
                    add({"archive": path.name, "path": info.filename}, signature)
    else:
        for path in sorted(root.rglob("*")):
            if path.is_file() and out.resolve() not in path.resolve().parents:
                add({"archive": None, "path": path.relative_to(root).as_posix()}, file_hash(path))

    rows, read_errors = [], []
    with FrameReader(root) as reader:
        for key, group in sorted(groups.items()):
            refs = [v for _, v in sorted(group.pop("frames").items())]
            indices = [r["index"] for r in refs]
            flags = ["extracted_frame_fps_unverified"]
            if not group["identity_reviewed"]:
                flags.append("source_id_inferred_from_folder")
            if indices != list(range(indices[-1] + 1)):
                flags.append("frame_index_gaps")
            if len({r.get("archive") for r in refs}) > 1:
                flags.append("spans_archives")
            sizes = set()
            samples = refs if verify_images else [refs[0], refs[len(refs) // 2], refs[-1]]
            for ref in samples:
                try:
                    image = reader.read(ref)
                    sizes.add(image.size)
                except Exception as exc:
                    read_errors.append({"sequence_id": key, "index": ref["index"], "error": str(exc)})
                    flags.append("decode_error")
            if len(sizes) != 1:
                flags.append("inconsistent_dimensions")
            width, height = next(iter(sizes)) if len(sizes) == 1 else (None, None)
            rows.append({
                **group, "sequence_id": key, "num_frames": len(refs), "fps": None, "reported_sensor_fps": 8.7,
                "width": width, "height": height, "pose_path": None, "split": None,
                "quality_flags": sorted(set(flags)), "frames": refs,
                "content_fingerprint": object_hash([r["fingerprint"] for r in refs]),
            })
    blockers = []
    if unknown: blockers.append("unrecognized_files")
    if read_errors: blockers.append("image_decode_errors")
    if not rows: blockers.append("no_supported_frames")
    if (require_metadata or (label_policy is None and any(r["environment"] == "outdoor" for r in rows))) and any(not r["identity_reviewed"] for r in rows):
        blockers.append("recording_identity_review_required")
    if expected_archives is not None:
        expected = {f"EJUST-GAIT-Thermal-1_part_{i:03d}.zip" for i in range(1, expected_archives + 1)}
        if set(logical_archives) != expected:
            blockers.append("archive_set_mismatch")
    inventory = {"schema_version": 2, "recordings": rows, "training_blockers": blockers,
                 "metadata_sha256": object_hash(recording_metadata or {}),
                 "require_metadata": require_metadata}
    if label_policy is not None:
        inventory['label_policy'] = label_policy
        inventory['label_policy_sha256'] = object_hash(label_policy)
    target = out / "inventory.json"
    if target.exists() and json.loads(target.read_text()) != inventory:
        raise ValueError("Inventory changed. Use a new manifest directory; old inventories are immutable.")
    atomic_json(target, inventory)
    atomic_json(out / "recording_mapping.template.json", recording_templates)
    columns = ["sequence_id", "person_id", "source_recording_id", "representation", "condition",
               "environment", "num_frames", "width", "height", "fps", "quality_flags"]
    with (out / "dataset_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k]) if isinstance(row[k], list) else row[k] for k in columns})
    counts = {}
    for rep in sorted({r["representation"] for r in rows}):
        subset = [r for r in rows if r["representation"] == rep]
        counts[rep] = {
            "identities": len({r["person_id"] for r in subset}), "sequences": len(subset),
            "frames": sum(r["num_frames"] for r in subset),
            "conditions": dict(collections.Counter(r["condition"] for r in subset)),
        }
    summary = {
        "schema_version": 2, "archives": archives, "representations": counts,
        "source_checks": source_checks,
        "identity_policy": label_policy['mode'] if label_policy else 'reviewed_metadata_or_legacy_indoor_labels',
        "identity_alias_recordings": sum(r.get('identity_alias_applied', False) for r in rows),
        "identity_unreviewed_recordings": sum(not r['identity_reviewed'] for r in rows),
        "training_blockers": blockers, "assets": assets,
        "environment_counts": {e: len({r["person_id"] for r in rows if r["environment"] == e})
                               for e in ("indoor", "outdoor")},
        "cross_environment_identities": len({r["person_id"] for r in rows if r["environment"] == "indoor"}
                                           & {r["person_id"] for r in rows if r["environment"] == "outdoor"}),
        "unique_identities": len({r["person_id"] for r in rows}),
        "unique_source_recordings": len({r["source_recording_id"] for r in rows}),
        "duplicate_paths_deduplicated": duplicates, "unknown_files": unknown,
        "decode_errors": read_errors, "verified_all_images": verify_images,
        "fingerprint_mode": "sha256" if full_hash or not zip_paths else "zip_crc32",
        "inventory_sha256": file_hash(out / "inventory.json"),
        "suffix_counts": dict(suffixes),
    }
    atomic_json(out / "audit.json", summary)
    return summary


def audit_markdown(summary):
    lines = [
        "# Lokaler Datensatz-Audit", "",
        "Automatisch aus den tatsächlich vorhandenen Dateien erzeugt. Keine Aussage über noch fehlende Downloadteile.", "",
        "| Repräsentation | Identitäten | Sequenzen | Frames | Bedingungen |",
        "|---|---:|---:|---:|---|",
    ]
    for rep, row in summary["representations"].items():
        lines.append(f"| {rep} | {row['identities']} | {row['sequences']} | {row['frames']} | {row['conditions']} |")
    lines += [
        "", f"- Unbekannte Dateien: {len(summary['unknown_files'])}",
        f"- Dekodierfehler in geprüften Bildern: {len(summary['decode_errors'])}",
        f"- Alle Bilder dekodiert: {summary['verified_all_images']}",
        f"- Fingerprints: {summary['fingerprint_mode']}",
        f"- Quelldateien geprüft: {summary.get('source_checks', {})}",
        "- Bei entpackten Quellen werden Datei-SHA256 geprüft; ZIP-SHA256 stammen aus der verifizierten Extraktionsprovenienz.",
        f"- Identity policy: {summary.get('identity_policy', 'legacy')}",
        f"- Recordings with approved alias correction: {summary.get('identity_alias_recordings', 0)}",
        "- Dataset folder labels are not a claim of visually verified identities.",
        "- README reports FLIR ONE, 160×120, 8.7 Hz; extracted-frame timing remains unverified.",
        f"- Training blockers: {summary['training_blockers']}",
        f"- Other documented assets (not training inputs): {len(summary['assets'])}",
        f"- Identities by environment: {summary['environment_counts']}",
        "- Gray/RGB derselben Person/Bedingung/Umgebung erhalten dieselbe source_recording_id.",
        "- Namen und Originalpfade bleiben in gitignorierten Manifesten.",
        "- Kein Lizenztext in den bisher vorhandenen JPEG-Archiven; Dataset-Nutzungsbedingungen separat prüfen.", "",
    ]
    return "\n".join(lines)
