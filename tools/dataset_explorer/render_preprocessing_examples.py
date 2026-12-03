"""Render seeded, matched-frame detector comparisons from a thermal-gait inventory."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def display(ax, pixels, title=None):
    if pixels is not None:
        ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.text(.5, .5, "No accepted mask", transform=ax.transAxes, ha="center", va="center")
    if title:
        ax.set_title(title)
    ax.set_axis_off()


def overlay(ax, geometry):
    display(ax, geometry["gray"])
    mask = geometry["mask"]
    y, x = np.where(mask)
    if not x.size:
        return
    colour = np.zeros((*mask.shape, 4), dtype=np.float32)
    colour[mask] = (.1, .88, .58, .3)
    ax.imshow(colour, interpolation="nearest")
    ax.add_patch(Rectangle((x.min() - .5, y.min() - .5), np.ptp(x) + 1, np.ptp(y) + 1,
                           fill=False, color="#f6ce54", linewidth=1.25))


def annotate(ax, label):
    ax.text(.01, -.035, label, transform=ax.transAxes, ha="left", va="top", fontsize=8.5)


def save(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_detectors(reader, examples, cfgs, args):
    from thermal_gait.data.prepare import preprocess_frame, retained_geometry
    from thermal_gait.data.temporal import TemporalSequence

    legacy, frame_cfg, temporal_cfg = cfgs
    labels = ["Source grayscale", "Frame-wise detection", "Frame-wise crop",
              "Temporal detection", "Temporal crop"]
    if args.include_legacy:
        labels.insert(1, "Bright-foreground crop")
    n = len(labels)
    fig, axes = plt.subplots(len(examples), n, squeeze=False, figsize=(2.45*n, 2.15*len(examples)))
    provenance = []
    for row, (recording, pos) in zip(axes, examples):
        refs = recording["frames"]
        picture = reader.read(refs[pos]).convert("L")
        frame = retained_geometry(picture, frame_cfg)
        temporal = TemporalSequence(reader, refs, temporal_cfg).at(pos)
        display(row[0], picture)
        i = 1
        if args.include_legacy:
            result, reason = preprocess_frame(picture, legacy)
            display(row[i], result["silhouette"] if result else None)
            annotate(row[i], "Accepted" if result else reason.replace("_", " "))
            i += 1
        for j, geometry in enumerate((frame, temporal)):
            overlay(row[i+2*j], geometry)
            display(row[i+2*j+1], geometry["silhouette"] if geometry["mask_valid"] else None)
            annotate(row[i+2*j], geometry["quality_flag"].replace("_", " "))
        source_index = refs[pos]["index"]
        annotate(row[0], f'{recording["environment"].title()} / {recording["condition"]} / frame {source_index}')
        provenance.append({"sequence_id": recording["sequence_id"], "index": source_index,
                           "environment": recording["environment"], "condition": recording["condition"],
                           "framewise": frame["quality_flag"], "temporal": temporal["quality_flag"]})
    for ax, title in zip(axes[0], labels):
        ax.set_title(title)
    fig.subplots_adjust(hspace=.36, wspace=.07)
    save(fig, args.out / "detector_comparison.png")
    return provenance


def render_rejection(reader, references, rows, cfg, rng, args):
    from thermal_gait.data.temporal import TemporalSequence

    candidates = []
    for row in rows:
        if row["environment"] != "outdoor" or row["sequence_id"] not in references:
            continue
        accepted = set(row.get("mask_valid_indices", []))
        rec = references[row["sequence_id"]]
        positions = [i for i, ref in enumerate(rec["frames"]) if ref["index"] not in accepted]
        if positions:
            candidates.append((rec, positions))
    if not candidates:
        return None
    recording, positions = rng.choice(candidates)
    pos = rng.choice(positions)
    refs = recording["frames"]
    scene = TemporalSequence(reader, refs, cfg).at(pos)
    if scene["mask_valid"]:
        raise ValueError("Replayed mask differs from the saved rejection")
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.25))
    display(axes[0, 0], scene["gray"], "Overlay-suppressed frame")
    display(axes[0, 1], scene["background_image"], "Estimated background")
    display(axes[1, 0], np.minimum(255, scene["difference"].astype(np.int16) * 4), "Difference ×4")
    overlay(axes[1, 1], scene)
    axes[1, 1].set_title("No detection accepted")
    index = refs[pos]["index"]
    annotate(axes[1, 1], f'Frame {index} / {scene["quality_flag"].replace("_", " ")}')
    fig.subplots_adjust(hspace=.25, wspace=.08)
    save(fig, args.out / "tracking_diagnostics.png")
    return {"sequence_id": recording["sequence_id"], "index": index, "reason": scene["quality_flag"]}


def render_representations(reader, inventory, rng, out):
    sources = defaultdict(dict)
    for row in inventory:
        if row["environment"] == "indoor":
            sources[row["source_recording_id"]][row["representation"]] = row
    candidates = []
    names = {"gray": "Grayscale export", "rgb": "Colour thermal export", "rgb_alt": "Alternative colour export"}
    for source, exports in sorted(sources.items()):
        if "gray" not in exports or "rgb" not in exports:
            continue
        per_rep = {rep: {f["index"]: f for f in exports[rep]["frames"]} for rep in names if rep in exports}
        shared = sorted(set.intersection(*(set(refs) for refs in per_rep.values())))
        if shared:
            candidates.append((source, per_rep, shared))
    if not candidates:
        return None
    # Prefer an example illustrating all available export types.
    count = max(len(reps) for _, reps, _ in candidates)
    source, frames, shared = rng.choice([item for item in candidates if len(item[1]) == count])
    index = rng.choice(shared)
    fig, axes = plt.subplots(1, count, figsize=(3.6*count, 2.9), squeeze=False)
    for ax, (rep, refs) in zip(axes[0], frames.items()):
        picture = reader.read(refs[index])
        display(ax, picture.convert("L") if rep == "gray" else picture, names[rep])
    fig.subplots_adjust(wspace=.08)
    save(fig, out / "source_representations.png")
    return {"recording_id": source, "index": index, "representations": list(frames)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Experiment checkout")
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"))
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--framewise-cache", type=Path, required=True)
    parser.add_argument("--temporal-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-setting", type=int, default=1)
    parser.add_argument("--condition", choices=("normal", "bag", "fast"), default="bag")
    parser.add_argument("--include-legacy", action="store_true", help="Include historical bright-foreground crops")
    args = parser.parse_args()
    if args.data_root is None or args.samples_per_setting < 1:
        parser.error("Set DATA_ROOT or --data-root and select at least one sample per setting")
    sys.path.insert(0, str(args.repo.resolve() / "src"))
    from thermal_gait.data.audit import FrameReader
    from thermal_gait.utils import load_config

    inventory = read_json(args.inventory)["recordings"]
    gray = {r["sequence_id"]: r for r in inventory if r["representation"] == "gray"}
    if not gray:
        parser.error("Inventory does not contain grayscale recordings")
    frame_cfg = read_json(args.framewise_cache / "preprocessing.json")["config"]
    temporal_cfg = read_json(args.temporal_cache / "preprocessing.json")["config"]
    if frame_cfg["mode"] != "retain_v3" or temporal_cfg["mode"] != "background_v4":
        parser.error("Caches do not match the two detector recipes")
    legacy = load_config(args.repo / "configs" / "data.yaml")["preprocessing"]
    mask_rows = read_json(args.temporal_cache / "split_manifest.json")["recordings"]
    rng = random.Random(args.seed)
    examples = []
    for environment in ("indoor", "outdoor"):
        pool = sorted((r for r in gray.values() if r["environment"] == environment and
                       r["condition"] == args.condition), key=lambda r: r["sequence_id"])
        for row in rng.sample(pool, min(len(pool), args.samples_per_setting)):
            examples.append((row, rng.randrange(len(row["frames"]))))
    if not examples:
        parser.error("No grayscale recordings match the selected condition")
    args.out.mkdir(parents=True, exist_ok=True)
    with FrameReader(args.data_root) as reader:
        result = dict(seed=args.seed,
                      detector_examples=render_detectors(reader, examples, (legacy, frame_cfg, temporal_cfg), args),
                      outdoor_rejection=render_rejection(reader, gray, mask_rows, temporal_cfg, rng, args),
                      exports=render_representations(reader, inventory, rng, args.out))
    (args.out / "frame_examples.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.out / "frame_examples.json")


if __name__ == "__main__":
    main()
