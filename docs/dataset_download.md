# IEEE DataPort download on the training host

## AWS CLI download

[`scripts/download_dataset.sh`](../scripts/download_dataset.sh) downloads the dataset archives. The shared [`.env.example`](../.env.example) now includes
`S3_DATASET_PATH` and `LOCAL_DOWNLOAD_PATH` as well as the experiment roots.
Copy it to `.env` without replacing an existing file, enter your credentials,
then run (AWS CLI must already be installed):

```bash
test -e .env || cp .env.example .env
chmod 600 .env
nano .env
bash scripts/download_dataset.sh --dry-run
bash scripts/download_dataset.sh
```

Two changes matter: the script loads the repository `.env` using `set -a`,
`source "$ENV_FILE"`, `set +a`, preserving quoted spaces and expanding `${HOME}`.
The old `export $(grep ... | xargs)` does not handle those values correctly.
Only source your own configuration file. `ENV_FILE=/path/to/.env.local` can
select another file; sourced values take precedence over exported values.

The sync call adds `--no-overwrite` and filters for exactly the 57 provided ZIP
names. Ordinary `sync` also transfers updated files; [AWS documents
`--no-overwrite`](https://docs.aws.amazon.com/cli/latest/reference/s3/sync.html)
as transferring only files absent at the destination. This option requires a
sufficiently recent AWS CLI; if the installed version rejects it, update the CLI
or use the Python script below. Do not simply remove the flag.

The Bash version requires S3 prefix listing permission and **does not verify
existing ZIP contents**. It will also skip an existing incomplete or damaged
file. The Python variant below checks sizes, validates new ZIPs and requests
individual objects without listing the bucket. Both preserve existing files.

## Python alternative with ZIP checks

`scripts/download_dataset.py` downloads the 57 supplied S3 objects, parts
`001` through `057`, from `s3://ieee-dataport/data/896/106563/`. It needs Python
3.10–3.12 and the optional `download` dependencies, but no GPU or AWS CLI.

## Setup

From the repository directory, in the existing isolated environment:

```bash
source .venv/bin/activate
python -m pip install -e ".[download]"
# Copy only if .env does not already exist:
test -e .env || cp .env.example .env
chmod 600 .env
nano .env
```

Enter `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` from your IEEE DataPort
access. Temporary credentials additionally require `AWS_SESSION_TOKEN`; leave
it empty for a permanent key pair. The repository `.env` is read automatically,
without executing shell commands. Already exported variables take precedence;
remove stale exports with `unset` if you want to use the file's values.
Another file can be selected with `--env-file /path/to/.env.local`.
`.env` and `.env.*` are ignored by Git, except the empty `.env.example` template.

Choose persistent directories for the downloads and experiments. The template supports variable expansion; a literal `~` in `DATA_ROOT` is also expanded by the downloader.

## Download

```bash
# Optional: check access, existing files and exact remaining download size.
python scripts/download_dataset.py --dry-run

# Download missing parts. The same command can be repeated after interruption.
python scripts/download_dataset.py
```

Use `tmux` for a download that should survive terminal disconnection. The script
prints progress every ten seconds during each transfer. The destination disk
must have space for the remaining archives; it checks this before downloading.
Audit/preprocessing outputs need additional space later.

All selected objects are checked with S3 `HeadObject` before downloading; no
bucket listing permission is needed. Existing archives are compared with the
remote byte size and checked for a readable, nonempty ZIP directory, then
skipped. Add `--verify-existing` for a full CRC check of their contents too.
Existing files are **never overwritten**, including damaged or truncated files;
move such a file aside after inspection and rerun to replace the missing part.
Same size and a readable directory alone do not prove identical contents.

New archives are downloaded one at a time, with up to four transfer threads.
The SDK retries transient failures. Data first goes to a temporary `.part` file
inside `DATA_ROOT`; size and all ZIP CRCs are checked before the final `.zip`
name is published atomically without replacement. The script does not extract
the archives: the existing importer reads ZIPs directly and merges recordings
that span parts. Remote version IDs, where available, pin downloads; changed
object sizes/ETags abort publication. ETags are not treated as MD5 checksums.

On an ordinary error or Ctrl+C, temporary data is removed and completed ZIPs
remain. A rerun skips those completed ZIPs; **an interrupted individual ZIP is
downloaded again from the beginning**. A hard process kill may leave a hidden
`.gait-download-*` directory; it is not a completed archive and is ignored by
the dataset audit. Delete only such stale download directories after confirming
that no downloader is running.

For a subset, use e.g. `--first-part 4 --last-part 10`. `--data-root /path/to/zips`
overrides the destination in `.env`. S3 authorization errors return a nonzero
exit code: check the key pair, dataset access and temporary-token expiry. Only
set `AWS_REQUEST_PAYER=requester` if required by your access instructions; that
setting accepts requester-pays charges and is disabled by default.

## First audit with all parts

The downloader does not alter caches, manifests, splits or runs. The full
dataset must be audited and split afresh in the new workspace. Load the edited
`.env` into the shell explicitly for the existing experiment scripts:

```bash
set -a
source .env
set +a
# Ensure these refer to the NEW full-dataset workspace from .env:
printf '%s\n' "$WORK_ROOT" "$CACHE_ROOT" "$MANIFEST_ROOT" "$RUNS_ROOT"
bash scripts/run_chain.sh --smoke-only
```

Do not resume old three-ZIP training runs against the expanded dataset. This
download implementation is tested offline with synthetic ZIPs; access to the
real IEEE objects and their sizes must be verified on the training host with your credentials.

API references: [AWS CLI sync](https://docs.aws.amazon.com/cli/latest/reference/s3/sync.html),
[Boto3 credentials](https://docs.aws.amazon.com/boto3/latest/guide/credentials.html),
[S3 transfers](https://docs.aws.amazon.com/boto3/latest/guide/s3.html),
[Requester Pays](https://docs.aws.amazon.com/AmazonS3/latest/userguide/ObjectsinRequesterPaysBuckets.html),
[python-dotenv](https://github.com/theskumar/python-dotenv).
