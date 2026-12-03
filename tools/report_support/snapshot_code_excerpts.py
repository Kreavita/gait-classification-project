"""Export the actual repository lines referenced by the report's Typst excerpts."""
import argparse
import json
from pathlib import Path
import re


QUOTED = r'"(?:[^"\\]|\\.)*"'
EXCERPT = re.compile(
    rf'excerpt\(\s*(?:(?P<temporal>temporal)|models\s*\+\s*(?P<model>{QUOTED})|(?P<file>{QUOTED}))'
    rf'\s*,\s*(?P<begin>{QUOTED})\s*,\s*(?P<end>{QUOTED})\s*\)'
)


def locate(lines, prefix, file):
    matches = [i for i, line in enumerate(lines) if line.strip().startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching anchor in {file}: {prefix}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Live thermal_gait package directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("typst", type=Path, nargs="+")
    args = parser.parse_args()
    entries = {}
    source_root = args.source_root.resolve()
    for document in args.typst:
        for match in EXCERPT.finditer(document.read_text()):
            file = ("models/temporal.py" if match["temporal"] else
                    "models/" + json.loads(match["model"]) if match["model"] else json.loads(match["file"]))
            key = json.loads(match["begin"]), json.loads(match["end"])
            if key in entries.get(file, {}):
                continue
            source = (source_root/file).resolve()
            if not source.is_relative_to(source_root):
                raise ValueError(f"Excerpt path outside the source root: {file}")
            lines = source.read_text().splitlines()
            first, last = [locate(lines, anchor, file) for anchor in key]
            if first > last:
                raise ValueError(f"Reversed excerpt in {file}")
            entries.setdefault(file, {})[key] = dict(begin=key[0], end=key[1], line=first+1, lines=lines[first:last+1])
    if not entries:
        raise ValueError("No Typst excerpt calls matched")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({file:list(snippets.values()) for file, snippets in entries.items()}, indent=2)+"\n")


if __name__ == "__main__":
    main()
