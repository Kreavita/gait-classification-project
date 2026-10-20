import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from thermal_gait.data.audit import audit, audit_markdown


def main():
    p = argparse.ArgumentParser(description="Audit actual ZIP shards or extracted frame folders")
    p.add_argument("--data-root", required=True)
    p.add_argument("--manifest-dir", default="manifests")
    p.add_argument("--out", default="docs/dataset_audit.md")
    p.add_argument("--full-hash", action="store_true", help="SHA256 all frames and archives (reads all data)")
    p.add_argument("--verify-images", action="store_true", help="Decode every frame, not just 3 per sequence")
    args = p.parse_args()
    result = audit(args.data_root, args.manifest_dir, full_hash=args.full_hash, verify_images=args.verify_images)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(audit_markdown(result))
    print(path)


if __name__ == "__main__":
    main()
