"""Fetch a pinned official checkout; never modify an existing dirty checkout."""
import argparse
import subprocess
from pathlib import Path

COMMIT = "4d228e154ae6f7473db49e0ef33493be0c137601"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--destination", default="external/OpenGait")
    args = p.parse_args()
    path = Path(args.destination)
    if not path.exists():
        subprocess.run(["git", "clone", "https://github.com/ShiqiYu/OpenGait.git", str(path)], check=True)
    current = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if dirty:
        raise SystemExit("Checkout is dirty. Preserve it and choose a fresh --destination.")
    if current != COMMIT:
        subprocess.run(["git", "-C", str(path), "fetch", "origin", COMMIT], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", COMMIT], check=True)
    print(f"OpenGait ready: {path}, commit={COMMIT}")


if __name__ == "__main__":
    main()
