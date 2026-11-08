"""Download missing EJUST-GAIT-Thermal-1 ZIP parts 001--057 from IEEE DataPort.

Reads the repository .env without executing shell code. Existing files are never
overwritten. Requires the optional download dependencies; no PyTorch or GPU needed.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "ieee-dataport"
PREFIX = "data/896/106563"
PART_COUNT = 57


def part_name(number):
    return f"EJUST-GAIT-Thermal-1_part_{number:03d}.zip"


def validate_zip(path, expected_size, *, crc=False):
    if not path.is_file() or path.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch or non-file at {path}. Existing files are not replaced; "
                           "inspect and move the conflicting file before retrying.")
    try:
        with zipfile.ZipFile(path) as archive:
            if not archive.infolist():
                raise zipfile.BadZipFile("empty ZIP")
            if crc and archive.testzip() is not None:
                raise zipfile.BadZipFile("CRC mismatch")
    except (zipfile.BadZipFile, RuntimeError, EOFError, NotImplementedError, zlib.error) as exc:
        raise RuntimeError(f"ZIP integrity check failed: {path}. File was not replaced.") from exc


class Progress:
    def __init__(self, name, total):
        self.name, self.total = name, total
        self.done = 0
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def __call__(self, count):
        with self.lock:
            self.done += count
            now = time.monotonic()
            if now - self.last >= 10:
                print(f"  {self.name}: {100 * self.done / self.total:.1f}%", flush=True)
                self.last = now


def download_parts(client, destination, parts, *, transfer_config=None, extra_args=None,
                   dry_run=False, verify_existing=False):
    """Plan with HEAD requests only, then download and publish validated ZIPs."""
    extra_args = extra_args or {}
    pending, skipped = [], 0
    for number in parts:
        name = part_name(number)
        key = f"{PREFIX}/{name}"
        metadata = client.head_object(Bucket=BUCKET, Key=key, **extra_args)
        size = metadata["ContentLength"]
        if size <= 0:
            raise RuntimeError(f"Empty remote object: {name}")
        path = destination / name
        if path.exists() or path.is_symlink():
            validate_zip(path, size, crc=verify_existing)
            print(f"SKIP {name} (size and ZIP {'CRC' if verify_existing else 'directory'} checked)", flush=True)
            skipped += 1
        else:
            pending.append((path, key, size, metadata))

    needed = sum(item[2] for item in pending)
    print(f"{skipped} present; {len(pending)} missing; download {needed / 2**30:.2f} GiB. "
          f"Destination: {destination}", flush=True)
    if dry_run:
        for path, _, size, _ in pending:
            print(f"WOULD DOWNLOAD {path.name} ({size / 2**20:.1f} MiB)")
        return 0
    if not pending:
        return 0
    destination.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(destination).free
    if needed > free:
        raise RuntimeError(f"Insufficient disk space: need {needed / 2**30:.2f} GiB, "
                           f"available {free / 2**30:.2f} GiB.")

    for index, (path, key, size, metadata) in enumerate(pending, 1):
        print(f"DOWNLOAD [{index}/{len(pending)}] {path.name}", flush=True)
        # Same filesystem for atomic publication. A unique private directory also
        # keeps interrupted downloads out of the audit's **/*.zip discovery.
        with tempfile.TemporaryDirectory(prefix=".gait-download-", dir=destination) as temporary:
            partial = Path(temporary) / f"{path.name}.part"
            request_args = dict(extra_args)
            if metadata.get("VersionId"):
                request_args["VersionId"] = metadata["VersionId"]
            client.download_file(BUCKET, key, str(partial), ExtraArgs=request_args,
                                 Config=transfer_config, Callback=Progress(path.name, size))
            print(f"  Checking size and ZIP CRC: {path.name}", flush=True)
            validate_zip(partial, size, crc=True)
            # Detect remote replacement between planning and download, without
            # treating an S3 ETag (possibly multipart) as a file MD5 checksum.
            current = client.head_object(Bucket=BUCKET, Key=key, **request_args)
            if any(current.get(field) != metadata.get(field) for field in ("ContentLength", "ETag")):
                raise RuntimeError(f"Remote object changed during download: {path.name}. Retry.")
            # os.link creates the final name atomically and fails if it exists,
            # unlike rename/replace, which could overwrite a concurrent download.
            try:
                os.link(partial, path)
            except FileExistsError:
                raise RuntimeError(f"Destination appeared during download: {path}. "
                                   "Nothing overwritten; rerun to check it.") from None
        print(f"OK {path.name}", flush=True)
    return len(pending)


def load_environment(path):
    from dotenv import load_dotenv

    if not path.is_file():
        raise RuntimeError(f"Environment file not found: {path}. Copy .env.example to .env "
                           "and enter your AWS credentials, or select --env-file.")
    load_dotenv(path, override=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--data-root", help="Override DATA_ROOT from .env")
    parser.add_argument("--first-part", type=int, default=1)
    parser.add_argument("--last-part", type=int, default=PART_COUNT)
    parser.add_argument("--dry-run", action="store_true", help="Check S3 access, sizes and local files; no downloads")
    parser.add_argument("--verify-existing", action="store_true", help="Also read every existing ZIP and check all CRCs")
    args = parser.parse_args(argv)
    if not 1 <= args.first_part <= args.last_part <= PART_COUNT:
        parser.error(f"Require 1 <= first-part <= last-part <= {PART_COUNT}")
    try:
        import boto3
        from boto3.exceptions import Boto3Error
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
        load_environment(args.env_file.expanduser())
    except ImportError:
        print('Missing download dependencies. Run: python -m pip install -e ".[download]"', file=sys.stderr)
        return 1
    except (RuntimeError, OSError) as exc:
        print(f"DOWNLOAD FAILED: {exc}", file=sys.stderr)
        return 1

    # Require the two explicit access keys to avoid accidentally falling back to
    # an unrelated Coder instance role when .env still contains empty placeholders.
    if not all(os.environ.get(key, "").strip() for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")):
        print("Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env. "
              "Temporary credentials also require AWS_SESSION_TOKEN.", file=sys.stderr)
        return 1
    payer = os.environ.get("AWS_REQUEST_PAYER", "").strip()
    if payer not in ("", "requester"):
        print("AWS_REQUEST_PAYER must be empty or requester.", file=sys.stderr)
        return 1
    destination = Path(os.path.expandvars(args.data_root or os.environ.get("DATA_ROOT") or "~/gait-zips")).expanduser().absolute()
    try:
        client = boto3.client("s3", region_name=os.environ.get("AWS_DEFAULT_REGION") or "us-east-1",
                              config=Config(retries={"mode": "standard", "total_max_attempts": 5},
                                            connect_timeout=15, read_timeout=60))
        completed = download_parts(
            client, destination, range(args.first_part, args.last_part + 1),
            transfer_config=TransferConfig(max_concurrency=4, num_download_attempts=5),
            extra_args={"RequestPayer": payer} if payer else {},
            dry_run=args.dry_run, verify_existing=args.verify_existing,
        )
    except ClientError as exc:
        # Do not print raw AWS responses/signing details or environment values.
        code = str(exc.response.get("Error", {}).get("Code", "Unknown"))
        safe_code = code if code.isalnum() else "Unknown"
        print(f"S3 access failed ({safe_code}). Check IEEE DataPort access, key pair, "
              "session-token expiry and region. Existing ZIPs were preserved.", file=sys.stderr)
        return 1
    except (BotoCoreError, Boto3Error) as exc:
        print(f"AWS request failed ({type(exc).__name__}). Check connection and AWS configuration; "
              "rerun the same command. Existing ZIPs were preserved.", file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as exc:
        print(f"DOWNLOAD FAILED: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Completed ZIPs are preserved; rerun the same command.", file=sys.stderr)
        return 130
    print("Dry run complete." if args.dry_run else f"Complete: {completed} new ZIPs; all selected parts present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
