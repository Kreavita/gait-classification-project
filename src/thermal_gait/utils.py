from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import yaml


class BlockedExperiment(RuntimeError):
    """A prerequisite is missing; this is not a successful experiment."""


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def atomic_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def merge(base, override):
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(path: str | Path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"Config inheritance cycle at {path}")
    seen.add(path)
    text = os.path.expandvars(path.read_text())
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in {path}")
    parent = cfg.pop("extends", None)
    if parent:
        cfg = merge(load_config(path.parent / parent, seen), cfg)
    return cfg


def git_info(cwd=None, tracked_only=False):
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status_args = ["status", "--porcelain"]
    if tracked_only:
        status_args.append("--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run(*status_args))}


def environment():
    import importlib.metadata
    import torch
    packages = {}
    for name in ["thermal-gait", "torch", "torchvision", "numpy", "xlstm", "transformers"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": packages, "git": git_info(), "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        result["gpu"] = torch.cuda.get_device_name()
        result["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        result["bf16_supported"] = torch.cuda.is_bf16_supported()
    return result
