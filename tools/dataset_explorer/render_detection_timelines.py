"""Compare mask acceptance on matched thermal frames and render review contact sheets."""
import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from render_preprocessing_examples import display, read_json


def ranges(indices):
    for _, group in groupby(enumerate(indices), lambda pair: pair[1] - pair[0]):
        values = [value for _, value in group]
        yield values[0] - .5, len(values)


def draw_timelines(series, labels, path):
    layers = [("temporal", "Temporal", "#007f73"), ("framewise", "Frame-wise", "#4b66a0")]
    if all("bright" in row for row in series):
        layers.append(("bright", "Bright foreground", "#b76915"))
    height = (1.55 if len(layers) == 3 else 1.28)*len(series) + .62
    fig, axes = plt.subplots(len(series), 1, figsize=(8.8, height),
                             squeeze=False, layout="constrained")
    for ax, data in zip(axes[:, 0], series):
        indices = data["indices"]
        for y, (key, _, colour) in enumerate(layers, 1):
            accepted = set(data[key])
            ax.broken_barh(list(ranges(indices)), (y-.29, .58), facecolors="#e2e8ed")
            ax.broken_barh(list(ranges(sorted(accepted))), (y-.29, .58), facecolors=colour)
        reviewed = labels.get(data["id"], {})
        for state, marker, colour in (("present", "o", "#27515c"), ("absent", "x", "#a35319")):
            points = reviewed.get(state, [])
            if not set(points) <= set(indices):
                raise ValueError(f'Review points outside recording {data["id"]}')
            ax.scatter(points, [0]*len(points), marker=marker, color=colour, s=22, zorder=3)
        ax.set(xlim=(indices[0]-.5, indices[-1]+.5), ylim=(-.37, len(layers)+.42),
               yticks=range(len(layers)+1), yticklabels=["Visual check", *[layer[1] for layer in layers]],
               xlabel="Source frame index",
               title=f'{data["setting"].title()} / {data["condition"]} / {data["id"].removeprefix("rec_")[:8]}')
        ax.xaxis.grid(alpha=.18)
        ax.set_axisbelow(True)
    if labels:
        handles = [Patch(color=colour, label=f"{name} accepted") for _, name, colour in reversed(layers)]
        handles += [Patch(color="#e2e8ed", label="Rejected"), Line2D([], [], marker="o", ls="none", color="#27515c", label="Walker visible"),
                   Line2D([], [], marker="x", ls="none", color="#a35319", label="Walker absent")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3 if len(layers) == 3 else 5, frameon=False, fontsize=8)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def review_sheet(reader, refs, series, out, focus):
    positions = set(np.linspace(0, len(refs)-1, min(27, len(refs)), dtype=int))
    positions.update(i for i, ref in enumerate(refs) if ref["index"] in focus)
    fig, axes = plt.subplots((len(positions)+5)//6, 6, figsize=(13, 1.68*((len(positions)+5)//6)),
                             squeeze=False, layout="constrained")
    temporal = set(series["temporal"])
    framewise = set(series["framewise"])
    for ax in axes.ravel():
        ax.axis("off")
    for ax, pos in zip(axes.ravel(), sorted(positions)):
        ref = refs[pos]
        index = ref["index"]
        title = f'{index}  FW {int(index in framewise)} / T {int(index in temporal)}'
        display(ax, reader.read(ref).convert("L"), title)
    fig.savefig(out/f'review_{series["id"]}.png', dpi=110, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"))
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--framewise-cache", type=Path)
    parser.add_argument("--mixed-cache", type=Path)
    parser.add_argument("--recording", action="append", help="Sequence ID. Repeat for each track.")
    parser.add_argument("--series", type=Path, help="Plot already measured frame statuses")
    parser.add_argument("--review-labels", type=Path, help="Manually checked source indices by sequence and state")
    parser.add_argument("--contact-sheets", action="store_true")
    parser.add_argument("--include-legacy", action="store_true", help="Replay the bright-foreground detector")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    labels = read_json(args.review_labels) if args.review_labels else {}
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "path"})
    if args.series is not None:
        draw_timelines(read_json(args.series), labels, args.out/"detector_timelines.svg")
        return
    if not all((args.data_root, args.inventory, args.framewise_cache, args.mixed_cache, args.recording)):
        parser.error("Replaying requires data root, inventory, both caches and recording IDs")
    sys.path.insert(0, str(args.repo.resolve()/"src"))
    from thermal_gait.data.audit import FrameReader
    from thermal_gait.data.prepare import foreground_geometry, retained_geometry
    from thermal_gait.utils import load_config

    raw = {r["sequence_id"]: r for r in read_json(args.inventory)["recordings"]}
    temporal = {r["sequence_id"]: r for r in read_json(args.mixed_cache/"split_manifest.json")["recordings"]}
    cfg = read_json(args.framewise_cache/"preprocessing.json")["config"]
    if cfg["mode"] != "retain_v3":
        raise ValueError("Expected saved frame-wise detector recipe")
    bright_cfg = load_config(args.repo / "configs/data.yaml")["preprocessing"] if args.include_legacy else None
    series = []
    with FrameReader(args.data_root) as reader:
        for key in args.recording:
            row, cached = raw[key], temporal[key]
            refs = row["frames"]
            indices = [f["index"] for f in refs]
            if row["representation"] != "gray" or indices != cached["frame_indices"]:
                raise ValueError(f"Source indices differ from prepared grayscale recording {key}")
            framewise = [f["index"] for f in refs if retained_geometry(reader.read(f),cfg)["mask_valid"]]
            data = {"id": key, "setting": row["environment"], "condition": row["condition"], "indices": indices,
                    "framewise": framewise, "temporal": cached["mask_valid_indices"]}
            if bright_cfg is not None:
                data["bright"] = [f["index"] for f in refs if foreground_geometry(reader.read(f), bright_cfg)["mask_valid"]]
            series.append(data)
            if args.contact_sheets:
                focus = [53] if key == "rec_45ccacd6eac9eb32_gray" else []
                review_sheet(reader, refs, data, args.out, focus)
    (args.out/"detector_timelines.json").write_text(json.dumps(series, separators=(",",":"))+"\n")
    if labels:
        draw_timelines(series, labels, args.out/"detector_timelines.svg")


if __name__ == "__main__":
    main()
