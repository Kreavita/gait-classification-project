"""Rebuild figures, scores and confusion matrices for the indoor condition study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

TASKS = ("pace_classification", "condition_classification")
TASK_NAMES = ("Normal / fast", "Normal / bag / fast")
MASK_MODELS = {"C00", "C01", "C02", "C03", "C06", "C09"}
TEAL, BLUE, GOLD, SLATE = "#007f73", "#4b66a0", "#b76915", "#627184"
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def join_scores(report, data):
    scores = {k: v["eligible"] for k, v in read(data/"indoor_cv_v1/pooled_metrics.json").items()}
    pairs = read(data/"indoor_cv_v1_plus_outdoor/paired_metrics.json")
    scores.update({f"plus_outdoor/{k}": v["plus_outdoor"] for k, v in pairs.items()})
    scores.update({k: v["overall"] for k, v in read(report/"pooled_new_metrics.json").items()})
    return {(arm, task, model.split("_")[0]): metrics for key, metrics in scores.items()
            for arm, task, model in [key.split("/")]}


def input_name(model):
    if model in MASK_MODELS:
        return "Silhouette"
    if model == "C16":
        return "Background context"
    if model == "speed":
        return "Centroid speed"
    if model == "C08":
        return "Thermal + learned mask"
    return "Full-scene thermal"


def make_table(scores, models):
    out = []
    for model, name in sorted(models.items()):
        values = []
        matrices = []
        for task in TASKS:
            expected = 44 if task == TASKS[0] else 64
            num_classes = 2 if task == TASKS[0] else 3
            class_counts = [22, 22] if task == TASKS[0] else [22, 20, 22]
            for arm in ("retain_v3", "background_v4", "plus_outdoor"):
                row = scores.get((arm, task, model))
                if row is None:
                    assert arm == "retain_v3" and input_name(model).startswith(("Thermal", "Full-scene"))
                    values.append("—")
                    matrices.append(None)
                else:
                    assert row["recordings"] == expected, (arm, task, model)
                    values.append(f'{row["macro_f1"]*100:.1f}')
                    counts = np.asarray(row["confusion_matrix"])
                    assert counts.shape == (num_classes, num_classes), (arm, task, model)
                    assert counts.sum(axis=1).tolist() == class_counts, (arm, task, model)
                    matrices.append(counts.tolist())
        out.append({"id": model, "name": name, "input": input_name(model), "scores": values, "matrices": matrices})
    return out


def save(fig, output, name):
    fig.savefig(output/name, bbox_inches="tight", pad_inches=.09, facecolor="white")
    plt.close(fig)


def plot_outdoor(scores, models, output):
    order = sorted(models, key=lambda m: scores["background_v4", TASKS[1], m]["macro_f1"], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.15, 5.4), sharey=True, layout="constrained")
    deltas = []
    for axis, task, title in zip(axes, TASKS, TASK_NAMES):
        vals = [100*(scores["plus_outdoor", task, m]["macro_f1"] - scores["background_v4", task, m]["macro_f1"])
                for m in order]
        deltas.extend(vals)
        axis.barh(np.arange(len(order)), vals, color=[TEAL if x > 0 else GOLD for x in vals], height=.66)
        axis.axvline(0, color="#353e44", linewidth=.7)
        for i, value in enumerate(vals):
            right = value >= 0
            axis.text(value + (.65 if right else -.65), i, f"{value:+.1f}" if value else "0.0",
                      ha="left" if right else "right", va="center", fontsize=8)
        axis.set(xlim=(-40, 10), title=title, xlabel="Change in macro-F1 (percentage points)")
        axis.xaxis.grid(alpha=.2)
        axis.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(order)), [models[m] for m in order])
    axes[0].invert_yaxis()
    assert sum(x < 0 for x in deltas) == 27 and sum(x == 0 for x in deltas) == 1
    save(fig, output, "outdoor_training_effect.svg")


def plot_geometry(data, output):
    geometry = [read(data/"indoor_cv_v1"/mode/"geometry.json") for mode in ("retain_v3", "background_v4")]
    assert len(geometry[0]) == 64 and set(geometry[0]) == set(geometry[1])
    fig, axes = plt.subplots(2, 2, figsize=(7.65, 4.75), layout="constrained")
    for axis, (region, key, title) in zip(axes.ravel(), (
            ("mask", "median", "Mask area (% of frame)"),
            ("box", "median", "Bounding box area (% of frame)"),
            ("mask", "relative_mad", "Within-recording mask variability (%)"),
            ("box", "relative_mad", "Within-recording box variability (%)"))):
        values = [[100*r[region][key] for r in stage.values() if r[region] is not None] for stage in geometry]
        assert all(len(x) == 64 for x in values)
        artists = axis.boxplot(values, tick_labels=("Frame-wise", "Temporal"),
                               patch_artist=True, medianprops={"color": "white", "linewidth": 1.8},
                               flierprops={"markersize": 3, "markeredgecolor": SLATE})
        for box, colour in zip(artists["boxes"], (BLUE, TEAL)):
            box.set(facecolor=colour, edgecolor=colour)
        axis.set_title(title)
        axis.set_ylim(bottom=0)
        axis.yaxis.grid(alpha=.22)
        axis.set_axisbelow(True)
    save(fig, output, "detector_stability.svg")


def draw_confusion(ax, matrix, names, title):
    values = np.asarray(matrix)
    ax.imshow(values, cmap="Blues", norm=Normalize(0, 22))
    for (row, col), value in np.ndenumerate(values):
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value > 11 else "#1f2e3a")
    ax.set(xticks=range(len(names)), xticklabels=names,
           yticks=range(len(names)), yticklabels=names, title=title)


def plot_confusions(scores, output):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.65), layout="constrained")
    for i, (model, name) in enumerate((("C07", "Frozen VideoMAE"), ("C09", "FoundationGait"))):
        for j, task in enumerate(TASKS):
            matrix = scores["background_v4", task, model]["confusion_matrix"]
            names = ("Normal", "Fast") if j == 0 else ("Normal", "Bag", "Fast")
            ax = axes[i,j]
            draw_confusion(ax, matrix, names, f"{name} / {'pace' if j == 0 else 'three classes'}")
            if i == 1:
                ax.set_xlabel("Predicted")
            if j == 0:
                ax.set_ylabel("True")
    save(fig, output, "indoor_confusions.svg")


def plot_profile_confusions(rows, output):
    folder = output/"classifier_confusions"
    folder.mkdir(exist_ok=True)
    regimes = ("Frame-wise", "Primary", "Outdoor")
    for row in rows:
        active = [i for i, matrix in enumerate(row["matrices"][:3]) if matrix is not None]
        fig, axes = plt.subplots(2, len(active), figsize=(2.35*len(active), 3.85),
                                 squeeze=False, layout="constrained")
        for j, regime in enumerate(active):
            for task, (task_title, names) in enumerate((("Pace", ("N", "F")),
                                                       ("Three classes", ("N", "B", "F")))):
                ax = axes[task, j]
                title = regimes[regime] if task == 0 else ""
                draw_confusion(ax, row["matrices"][task*3+regime], names, title)
                if j == 0:
                    ax.set_ylabel(f"{task_title}\nTrue")
                if task == 1:
                    ax.set_xlabel("Predicted")
        save(fig, folder, row["id"] + ".svg")


def plot_validation(report, output):
    peaks = read(report/"foundationgait_validation_peaks.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 3.1), sharey=True, layout="constrained")
    for ax, task, title in zip(axes, TASKS, TASK_NAMES):
        ax.plot(range(1, 5), peaks["retain_v3"][task], "o-", color=BLUE, label="Frame-wise thresholding")
        ax.plot(range(1, 5), peaks["background_v4"][task], "s-", color=TEAL, label="Temporal masking")
        ax.set(xlabel="Outer fold", xticks=range(1, 5), ylim=(.4, 1.045), title=title)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Peak validation macro-F1")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8.5)
    save(fig, output, "foundationgait_validation.svg")


def plot_runtime(report, models, output):
    timers = read(report/"runtime_by_model.json")
    values = {}
    for stage, runs in timers.items():
        for model, data in runs.items():
            key = model.split("_")[0]
            values.setdefault(key, []).append((stage, data["median"], data["count"]))
    order = sorted(values, key=lambda model: max(m for _, m, _ in values[model]), reverse=True)
    fig, ax = plt.subplots(figsize=(7.9, 5.0), layout="constrained")
    palette = {"initial": (BLUE, "o", "Initial indoor"), "initial_outdoor": (SLATE, "s", "Initial outdoor training"),
               "extension": (TEAL, "D", "Extension")}
    for stage, (colour, marker, label) in palette.items():
        times, positions = [], []
        for i, model in enumerate(order):
            for key, elapsed, _ in values[model]:
                if stage == key:
                    times.append(elapsed)
                    positions.append(i)
        ax.scatter(times, positions, color=colour, marker=marker, s=29, label=label, zorder=3)
    ax.set(xscale="log", yticks=range(len(order)), yticklabels=[models[m] for m in order],
           xlabel="Median elapsed time per full run (seconds, logarithmic scale)")
    ax.xaxis.grid(alpha=.22, which="both")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    save(fig, output, "indoor_runtimes.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=ROOT, help="Report directory")
    parser.add_argument("--experiment-data", type=Path,
                        help="Metrics and geometry directory. Defaults to the report archive.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = args.report_root/"evidence/indoor_cv_open_v1"
    data = args.experiment_data or args.report_root/"evidence/indoor_reference"
    output = args.out or args.report_root/"assets"
    labels = {d["id"]: d["name"] for d in read(args.report_root/"models.json")}
    labels["C07b"] = "VideoMAE, last-block tuning"
    scores = join_scores(report, data)
    output.mkdir(parents=True, exist_ok=True)
    rows = make_table(scores, labels)
    (report/"indoor_comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype":"path"})
    plot_outdoor(scores, labels, output)
    plot_geometry(data, output)
    plot_confusions(scores, output)
    plot_profile_confusions(rows, output)
    plot_validation(report, output)
    plot_runtime(report, labels, output)


if __name__ == "__main__":
    main()
