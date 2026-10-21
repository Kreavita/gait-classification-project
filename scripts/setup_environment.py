"""Install the project in an isolated venv, including NVIDIA container images.

Run with an available Python 3.10--3.12, e.g. python3.12 scripts/setup_environment.py.
Container pip constraints are removed only from child processes, never system files.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA_MODULES = ["__init__.py", "audit.py", "dataset.py", "prepare.py", "splits.py"]


def installation_environment():
    env = os.environ.copy()
    for key in ["PIP_CONSTRAINT", "PIP_BUILD_CONSTRAINT", "PIP_REQUIREMENT",
                "PIP_TARGET", "PIP_PREFIX", "PYTHONPATH", "PYTHONHOME",
                "PYTEST_ADDOPTS", "PYTEST_PLUGINS"]:
        env.pop(key, None)
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_USER="false", PIP_REQUIRE_VIRTUALENV="true",
               PYTHONNOUSERSITE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    return env


def check_project(root):
    missing = [str(Path("src/thermal_gait/data") / name) for name in DATA_MODULES
               if not (root / "src/thermal_gait/data" / name).is_file()]
    if missing:
        raise RuntimeError("Incomplete checkout: " + ", ".join(missing)
                           + ". Sync the data source package from the corrected repository; "
                           "the old .gitignore rule data/ excluded it from Git.")


def check_venv(path):
    if path.exists() and any(path.iterdir()):
        config = path / "pyvenv.cfg"
        if not config.is_file():
            raise RuntimeError(f"{path} is not a venv. Choose a new --venv path.")
        values = dict(line.split("=", 1) for line in config.read_text().splitlines() if "=" in line)
        values = {k.strip(): v.strip().lower() for k, v in values.items()}
        if values.get("include-system-site-packages") != "false":
            raise RuntimeError(f"{path} exposes system packages. Choose a new --venv path.")
        version = values.get("version", "").split(".")[:2]
        if version != [str(n) for n in sys.version_info[:2]]:
            raise RuntimeError(f"{path} uses another Python version. Choose a new --venv path.")


def install(path, env, torch_index, skip_tests=False):
    def run(command):
        subprocess.run([str(arg) for arg in command], cwd=ROOT, env=env, check=True)

    check_project(ROOT)
    check_venv(path)
    python = path / "bin/python"
    if not (path / "pyvenv.cfg").exists() or not python.exists():
        try:
            run([sys.executable, "-I", "-m", "venv", path])
        except subprocess.CalledProcessError:
            # Debian-derived images may lack ensurepip. Base pip can manage a
            # pip-less venv via --python without installing into the base image.
            run([sys.executable, "-I", "-m", "venv", "--without-pip", path])
    check_venv(path)
    run([python, "-I", "-c", "import sys; assert sys.prefix != sys.base_prefix, 'Expected a venv'"])
    pip_present = subprocess.run([str(python), "-I", "-m", "pip", "--version"], env=env,
                                 cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not pip_present:
        run([sys.executable, "-I", "-m", "pip", "--python", python, "install", "pip"])
    run([python, "-I", "-m", "pip", "install", "torch==2.6.0", "torchvision==0.21.0",
         "--index-url", torch_index])
    run([python, "-I", "-m", "pip", "install", "-e", ".[xlstm,transformers,opengait,test]"])
    run([python, "-I", "-c", "import thermal_gait.data.audit, thermal_gait.training.runner"])
    run([python, ROOT / "scripts/setup_opengait.py"])
    run([python, "-I", "-m", "pip", "check"])
    if not skip_tests:
        run([python, "-I", "-m", "pytest", "-q"])
    run([python, "-I", "-c", "import torch; print('CUDA available:', torch.cuda.is_available()); "
         "print('GPU:', torch.cuda.get_device_name(0), 'VRAM GiB:', "
         "round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)) "
         "if torch.cuda.is_available() else None"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", default=str(ROOT / ".venv"))
    parser.add_argument("--torch-index", default="https://download.pytorch.org/whl/cu124")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    if not (3, 10) <= sys.version_info[:2] < (3, 13):
        parser.error("Use Python 3.10, 3.11 or 3.12 to run this installer")
    path = Path(args.venv).absolute()
    print(f"Installing with Python {sys.version.split()[0]} into {path}", flush=True)
    print("Child processes use isolated pip configuration and no inherited container constraints.", flush=True)
    try:
        install(path, installation_environment(), args.torch_index, args.skip_tests)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"SETUP FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"Setup complete. Activate with: source {path}/bin/activate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
