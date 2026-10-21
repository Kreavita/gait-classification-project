"""Audit ZIP shards or extracted frames without extracting the full dataset."""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from PIL import Image

from thermal_gait.utils import atomic_json, file_hash, object_hash

REPRESENTATIONS = {
    "all_squash_data_gray_frames_1": ("indoor", "gray"),
    "all_squash_data_RGB_frames": ("indoor", "rgb"),
}
CONDITIONS = {"normal": "normal", "bag": "bag", "speed": "fast", "fast": "fast"}


def pseudonym(text, prefix):
    return prefix + hashlib.sha256(text.encode()).hexdigest()[:16]


def parse_frame(path, mappings=None):
    parts = PurePosixPath(path).parts
    if ".." in parts or PurePosixPath(path).is_absolute():
        raise ValueError("Unsafe archive path")
    known = REPRESENTATIONS | (mappings or {})
    matching = [(i, known[p]) for i, p in enumerate(parts) if p in known]
    if len(matching) != 1:
        raise ValueError("Unknown representation directory; add an explicit mapping")
    i, (environment, representation) = matching[0]
    if len(parts) != i + 3:
        raise ValueError("Expected representation/person_condition/frame.jpeg")
    folder, filename = parts[i + 1:]
    person, condition = folder.rsplit("_", 1)
    person = " ".join(unicodedata.normalize("NFKC", person).casefold().split())
    if condition.casefold() not in CONDITIONS or not person:
        raise ValueError("Unknown identity or condition suffix")
    condition = CONDITIONS[condition.casefold()]
    frame = int(PurePosixPath(filename).stem)
    # Gray/RGB are derivatives of the same source, not independent recordings.
    source = pseudonym(f"{person}|{environment}|{condition}", "rec_")
    return {
        "person_id": pseudonym(person, "p_"), "recording_id": source,
        "source_recording_id": source, "environment": environment,
        "condition": condition, "representation": representation, "frame_index": frame,
    }


class FrameReader:
    def __init__(self, root):
        self.root = Path(root)
        self.archives = {}

    def read(self, ref):
        if ref.get("archive"):
            name = ref["archive"]
            if name not in self.archives:
                self.archives[name] = zipfile.ZipFile(self.root / name)
            data = self.archives[name].read(ref["path"])
        else:
            data = (self.root / ref["path"]).read_bytes()
        fingerprint = ref.get("fingerprint")
        if fingerprint:
            actual = (f"crc32:{zlib.crc32(data):08x}:{len(data)}" if fingerprint.startswith("crc32:")
                      else hashlib.sha256(data).hexdigest())
            if actual != fingerprint:
                raise ValueError("Frame content differs from the audited inventory")
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB").copy()

    def close(self):
        for z in self.archives.values():
            z.close()
        self.archives.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def audit(data_root, out_dir, mappings=None, full_hash=False, verify_images=False):
    root, out = Path(data_root).resolve(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    unknown, archives, duplicates = [], [], 0
    suffixes = collections.Counter()
    zip_paths = sorted(root.glob("*.zip"))

    def add(ref, signature):
        nonlocal duplicates
        suffixes[PurePosixPath(ref["path"]).suffix.lower()] += 1
        if PurePosixPath(ref["path"]).suffix.lower() not in {".jpeg", ".jpg", ".png"}:
            unknown.append({"path": ref["path"], "reason": "unsupported file type"})
            return
        try:
            meta = parse_frame(ref["path"], mappings)
        except (ValueError, KeyError) as exc:
            unknown.append({"path": ref["path"], "reason": str(exc)})
            return
        key = meta["source_recording_id"] + "_" + meta["representation"]
        index = meta.pop("frame_index")
        if key not in groups:
            groups[key] = {**meta, "frames": {}}
        previous = groups[key]["frames"].get(index)
        if previous:
            if previous["fingerprint"] != signature:
                raise ValueError(f"Conflicting duplicate frame in {key}, index={index}")
            duplicates += 1
            return
        groups[key]["frames"][index] = {**ref, "index": index, "fingerprint": signature}

    if zip_paths:
        for path in zip_paths:
            with zipfile.ZipFile(path) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                archives.append({
                    "name": path.name, "files": len(infos), "compressed_bytes": path.stat().st_size,
                    "uncompressed_bytes": sum(i.file_size for i in infos),
                    "sha256": file_hash(path) if full_hash else None,
                })
                for info in infos:
                    # CRC inventory is cheap, not a cryptographic duplicate guarantee.
                    signature = (hashlib.sha256(z.read(info)).hexdigest() if full_hash
                                 else f"crc32:{info.CRC:08x}:{info.file_size}")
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
            flags = ["fps_unknown", "source_id_inferred_from_folder"]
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
                **group, "sequence_id": key, "num_frames": len(refs), "fps": None,
                "width": width, "height": height, "pose_path": None, "split": None,
                "quality_flags": sorted(set(flags)), "frames": refs,
                "content_fingerprint": object_hash([r["fingerprint"] for r in refs]),
            })
    atomic_json(out / "inventory.json", {"schema_version": 1, "recordings": rows})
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
        "schema_version": 1, "archives": archives, "representations": counts,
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
        "- FPS und native Sensorauflösung bleiben unbekannt; JPEG-Größe ist keine Sensorauflösung.",
        "- Gray/RGB derselben Person/Bedingung/Umgebung erhalten dieselbe source_recording_id.",
        "- Namen und Originalpfade bleiben in gitignorierten Manifesten.",
        "- Kein Lizenztext in den bisher vorhandenen JPEG-Archiven; Dataset-Nutzungsbedingungen separat prüfen.", "",
    ]
    return "\n".join(lines)
