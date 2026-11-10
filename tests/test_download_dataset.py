"""Offline download tests: synthetic ZIPs, no AWS credentials or dataset required."""
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_dataset", ROOT / "scripts/download_dataset.py")
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


def zip_bytes():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("synthetic.txt", "synthetic test data")
    return output.getvalue()


class FakeS3:
    def __init__(self):
        self.payload = zip_bytes()
        self.downloads = []
        self.heads = []
        self.failure = None

    def head_object(self, **kwargs):
        self.heads.append(kwargs)
        return {"ContentLength": len(self.payload), "ETag": '"synthetic-etag"'}

    def download_file(self, bucket, key, filename, **kwargs):
        self.downloads.append((bucket, key, kwargs))
        Path(filename).write_bytes(self.payload)
        kwargs["Callback"](len(self.payload))
        if self.failure:
            raise self.failure


def test_all_57_parts_and_second_run_only_checks_existing(tmp_path):
    s3 = FakeS3()
    existing = tmp_path / download.part_name(1)
    existing.write_bytes(s3.payload)
    before = existing.stat().st_mtime_ns
    assert download.download_parts(s3, tmp_path, range(1, 58)) == 56
    assert len(list(tmp_path.glob("*.zip"))) == 57
    assert existing.stat().st_mtime_ns == before
    assert s3.downloads[-1][1] == "data/896/106563/EJUST-GAIT-Thermal-1_part_057.zip"
    assert download.download_parts(s3, tmp_path, range(1, 58), verify_existing=True) == 0
    assert len(s3.downloads) == 56
    assert all(p.suffix == ".zip" for p in tmp_path.iterdir())


def test_dry_run_never_writes_or_downloads(tmp_path):
    s3 = FakeS3()
    out = tmp_path / "not-created"
    download.download_parts(s3, out, range(1, 58), dry_run=True)
    assert len(s3.heads) == 57
    assert not s3.downloads and not out.exists()


@pytest.mark.parametrize("failure", [OSError("network failed"), KeyboardInterrupt()])
def test_failed_download_never_publishes_partial_and_can_retry(tmp_path, failure):
    s3 = FakeS3()
    s3.failure = failure
    with pytest.raises(type(failure)):
        download.download_parts(s3, tmp_path, [1])
    assert list(tmp_path.iterdir()) == []
    s3.failure = None
    download.download_parts(s3, tmp_path, [1])
    assert (tmp_path / download.part_name(1)).read_bytes() == s3.payload


def test_existing_wrong_size_is_never_overwritten(tmp_path):
    s3 = FakeS3()
    path = tmp_path / download.part_name(1)
    path.write_bytes(b"keep this")
    with pytest.raises(RuntimeError, match="Size mismatch"):
        download.download_parts(s3, tmp_path, [1, 2])
    assert path.read_bytes() == b"keep this" and not s3.downloads


def test_crc_rejects_same_size_corruption_without_publishing(tmp_path):
    s3 = FakeS3()
    s3.payload = s3.payload.replace(b"synthetic test data", b"corrupted test data")
    with pytest.raises(RuntimeError, match="integrity"):
        download.download_parts(s3, tmp_path, [1])
    assert list(tmp_path.iterdir()) == []


def test_refuses_overwrite_when_target_appears_during_download(tmp_path):
    s3 = FakeS3()
    original = s3.download_file
    path = tmp_path / download.part_name(1)

    def concurrent_download(*args, **kwargs):
        original(*args, **kwargs)
        path.write_bytes(b"concurrent file")

    s3.download_file = concurrent_download
    with pytest.raises(RuntimeError, match="Destination appeared"):
        download.download_parts(s3, tmp_path, [1])
    assert path.read_bytes() == b"concurrent file"
    assert list(tmp_path.iterdir()) == [path]


def test_insufficient_space_stops_before_download(tmp_path, monkeypatch):
    s3 = FakeS3()
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(download.shutil, "disk_usage", lambda _: usage._replace(free=0))
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        download.download_parts(s3, tmp_path, [1])
    assert not s3.downloads


def test_changed_remote_object_is_not_published(tmp_path):
    s3 = FakeS3()
    original = s3.head_object

    def changed(**kwargs):
        metadata = original(**kwargs)
        if len(s3.heads) > 1:
            metadata["ETag"] = '"changed"'
        return metadata

    s3.head_object = changed
    with pytest.raises(RuntimeError, match="Remote object changed"):
        download.download_parts(s3, tmp_path, [1])
    assert list(tmp_path.iterdir()) == []


def test_requester_pays_and_version_propagate_to_transfer(tmp_path):
    s3 = FakeS3()
    original = s3.head_object
    s3.head_object = lambda **kwargs: dict(original(**kwargs), VersionId="test-version")
    download.download_parts(s3, tmp_path, [1], extra_args={"RequestPayer": "requester"})
    assert s3.downloads[0][2]["ExtraArgs"] == {"RequestPayer": "requester", "VersionId": "test-version"}
    assert s3.heads[-1]["VersionId"] == "test-version"
    assert all(call["RequestPayer"] == "requester" for call in s3.heads)


def test_env_example_expansion_and_environment_precedence(tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.setattr(download.os, "environ", download.os.environ.copy())
    for key in ("DATA_ROOT", "WORK_ROOT", "CACHE_ROOT", "MANIFEST_ROOT", "RUNS_ROOT",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "already-exported-test-key")
    monkeypatch.setenv("WORK_ROOT", str(tmp_path / "custom-work"))
    download.load_environment(ROOT / ".env.example")
    assert download.os.environ["DATA_ROOT"] == str(tmp_path / "gait-zips")
    assert download.os.environ["LOCAL_DOWNLOAD_PATH"] == str(tmp_path / "gait-zips")
    assert download.os.environ["S3_DATASET_PATH"] == "s3://ieee-dataport/data/896/106563/"
    assert download.os.environ["CACHE_ROOT"] == str(tmp_path / "custom-work/cache_background_v4")
    assert download.os.environ["AWS_ACCESS_KEY_ID"] == "already-exported-test-key"


def test_env_variants_ignored_but_example_trackable(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    names = [".env", ".env.coder", ".env.backup", ".env.example", "download.zip.part"]
    result = subprocess.run(["git", "check-ignore", "--stdin"], cwd=tmp_path,
                            input="\n".join(names), text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == [name for name in names if name != ".env.example"]


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    pytest.importorskip("boto3")
    pytest.importorskip("dotenv")
    monkeypatch.setattr(download.os, "environ", download.os.environ.copy())
    for key in ("DATA_ROOT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN", "AWS_DEFAULT_REGION", "AWS_REQUEST_PAYER"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / ".env"
    path.write_text(f'DATA_ROOT="{tmp_path}/zips"\n'
                    'AWS_ACCESS_KEY_ID="synthetic-key"\n'
                    'AWS_SECRET_ACCESS_KEY="synthetic-secret"\n'
                    'AWS_SESSION_TOKEN="synthetic-session"\n')
    return path


def test_cli_reads_env_and_downloads_selected_parts(cli_env, monkeypatch, capsys):
    import boto3

    s3 = FakeS3()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: s3)
    assert download.main(["--env-file", str(cli_env), "--first-part", "56"]) == 0
    assert len(list((cli_env.parent / "zips").glob("*.zip"))) == 2
    output = capsys.readouterr()
    assert "synthetic-secret" not in output.out + output.err
    assert "synthetic-session" not in output.out + output.err


def test_cli_empty_credentials_fail_before_network(cli_env, monkeypatch, capsys):
    import boto3

    cli_env.write_text('AWS_ACCESS_KEY_ID=""\nAWS_SECRET_ACCESS_KEY=""\n')
    monkeypatch.setattr(boto3, "client", lambda *a, **k: pytest.fail("Unexpected AWS access"))
    assert download.main(["--env-file", str(cli_env)]) == 1
    assert "Set AWS_ACCESS_KEY_ID" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["access", "retry"])
def test_cli_aws_errors_never_print_raw_response_or_secrets(cli_env, monkeypatch, capsys, kind):
    import boto3
    from boto3.exceptions import RetriesExceededError
    from botocore.exceptions import ClientError

    s3 = FakeS3()

    def failed_head(**kwargs):
        if kind == "retry":
            raise RetriesExceededError(RuntimeError("synthetic-secret"))
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "synthetic-secret"}}, "HeadObject")

    s3.head_object = failed_head
    monkeypatch.setattr(boto3, "client", lambda *a, **k: s3)
    assert download.main(["--env-file", str(cli_env)]) == 1
    output = capsys.readouterr()
    assert "synthetic-secret" not in output.out + output.err
    assert not s3.downloads


@pytest.mark.parametrize("dry_run", [False, True])
def test_bash_variant_loads_quoted_env_and_never_requests_overwrite(tmp_path, dry_run):
    env_file = tmp_path / ".env"
    example = (ROOT / ".env.example").read_text()
    example = example.replace('AWS_ACCESS_KEY_ID=""', 'AWS_ACCESS_KEY_ID="synthetic-key"')
    example = example.replace('AWS_SECRET_ACCESS_KEY=""', 'AWS_SECRET_ACCESS_KEY="synthetic-secret"')
    example = example.replace('${HOME}/gait-zips', '${HOME}/dataset with spaces')
    env_file.write_text(example)
    binary = tmp_path / "bin"
    binary.mkdir()
    fake_aws = binary / "aws"
    fake_aws.write_text(f"#!{sys.executable}\n"
                       "import json, os, sys\n"
                       "assert os.environ['AWS_SECRET_ACCESS_KEY'] == 'synthetic-secret'\n"
                       "with open(os.environ['FAKE_AWS_ARGS'], 'w') as f:\n"
                       "    json.dump(sys.argv[1:], f)\n")
    fake_aws.chmod(0o700)
    arguments_file = tmp_path / "aws_args.json"
    env = dict(os.environ, HOME=str(tmp_path), ENV_FILE=str(env_file),
               PATH=f"{binary}:{os.environ.get('PATH', '')}", FAKE_AWS_ARGS=str(arguments_file))
    command = ["bash", str(ROOT / "scripts/download_dataset.sh")]
    if dry_run:
        command.append("--dry-run")
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    arguments = json.loads(arguments_file.read_text())
    assert arguments[:4] == ["s3", "sync", f"s3://{download.BUCKET}/{download.PREFIX}/",
                             str(tmp_path / "dataset with spaces")]
    assert "--no-overwrite" in arguments and "--delete" not in arguments
    included = [arguments[i + 1] for i, arg in enumerate(arguments) if arg == "--include"]
    assert included == [download.part_name(i) for i in range(1, 58)]
    assert ("--dryrun" in arguments) == dry_run
    assert (tmp_path / "dataset with spaces").exists() != dry_run
    assert "synthetic-secret" not in result.stdout + result.stderr
