import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from thermal_gait.data.audit import audit, audit_markdown


def main():
    p = argparse.ArgumentParser(description="Audit actual ZIP shards or extracted frame folders")
    p.add_argument("--data-root", required=True)
    p.add_argument("--manifest-dir", default="manifests")
    p.add_argument("--out", type=Path, help="Markdown destination (defaults to the manifest directory)")
    p.add_argument("--full-hash", action="store_true", help="SHA256 primary files or fallback archives/members (reads all data)")
    p.add_argument("--verify-images", action="store_true", help="Decode every frame, not just 3 per sequence")
    p.add_argument("--metadata", type=Path, help="Reviewed recording mapping JSON")
    p.add_argument("--require-metadata", action="store_true")
    p.add_argument("--label-policy", type=Path, help="Explicit dataset-label policy with approved pseudonymous aliases")
    p.add_argument("--expected-archives", type=int, help="Expected source parts, present as extraction catalogs or ZIPs")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    result = audit(args.data_root, args.manifest_dir, full_hash=args.full_hash, verify_images=args.verify_images,
                   recording_metadata=json.loads(args.metadata.read_text()) if args.metadata else None,
                   require_metadata=args.require_metadata, expected_archives=args.expected_archives,
                   label_policy=json.loads(args.label_policy.read_text()) if args.label_policy else None)
    path = args.out or Path(args.manifest_dir) / "dataset_audit.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(audit_markdown(result))
    print(path)
    if args.strict and result["training_blockers"]:
        raise SystemExit("Audit blocked: " + ", ".join(result["training_blockers"]))


if __name__ == "__main__":
    main()
