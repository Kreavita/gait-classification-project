import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("setup_environment", ROOT / "scripts/setup_environment.py")
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


def test_gitignore_keeps_source_data_package_and_excludes_raw_data(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    names = ["data/raw.jpeg", *[f"src/thermal_gait/data/{name}" for name in setup.DATA_MODULES]]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    result = subprocess.run(["git", "check-ignore", "--stdin"], cwd=tmp_path, input="\n".join(names) + "\n",
                            text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == ["data/raw.jpeg"]


def test_installation_does_not_inherit_ngc_constraints_or_modify_parent(monkeypatch):
    monkeypatch.setenv("PIP_CONSTRAINT", "/etc/pip/constraint.txt")
    monkeypatch.setenv("PIP_BUILD_CONSTRAINT", "/etc/pip/build.txt")
    monkeypatch.setenv("PIP_USER", "true")
    monkeypatch.setenv("PIP_TARGET", "/some/base/site-packages")
    monkeypatch.setenv("PYTHONPATH", "/some/base/site-packages")
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.example.test")
    before = os.environ.copy()
    env = setup.installation_environment()
    assert env["PIP_CONFIG_FILE"] == os.devnull
    assert env["PIP_REQUIRE_VIRTUALENV"] == "true"
    assert env["PIP_USER"] == "false"
    assert not {"PIP_CONSTRAINT", "PIP_BUILD_CONSTRAINT", "PIP_TARGET", "PYTHONPATH"} & env.keys()
    assert env["HTTPS_PROXY"] == before["HTTPS_PROXY"]
    assert os.environ == before


def test_setup_stops_before_installing_when_source_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    def unexpected_command(*args, **kwargs):
        pytest.fail("Incomplete checkout must fail before running installer commands")
    monkeypatch.setattr(setup.subprocess, "run", unexpected_command)
    with pytest.raises(RuntimeError, match="Incomplete checkout"):
        setup.install(tmp_path / ".venv", {}, "unused")


def test_rejects_system_site_packages_and_existing_non_venv(tmp_path):
    (tmp_path / "keep.txt").write_text("preserve me")
    with pytest.raises(RuntimeError, match="not a venv"):
        setup.check_venv(tmp_path)
    config = tmp_path / "pyvenv.cfg"
    config.write_text(f"include-system-site-packages = true\nversion = {sys.version.split()[0]}\n")
    with pytest.raises(RuntimeError, match="system packages"):
        setup.check_venv(tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "preserve me"


def test_failed_torch_install_stops_before_project_install(tmp_path, monkeypatch):
    env_path = tmp_path / ".venv"
    env_path.mkdir()
    (env_path / "bin").mkdir()
    (env_path / "bin/python").touch()
    (env_path / "pyvenv.cfg").write_text(
        f"include-system-site-packages = false\nversion = {sys.version.split()[0]}\n")
    seen = []
    def run(command, **kwargs):
        seen.append(command)
        if "torch==2.6.0" in command:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(setup.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        setup.install(env_path, setup.installation_environment(), "https://example.test")
    assert len(seen) == 3
    assert all(".[xlstm,transformers,opengait,test]" not in cmd for cmd in seen)
