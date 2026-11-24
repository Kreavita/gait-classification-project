import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import _bootstrap  # noqa: F401
from thermal_gait.utils import load_config, object_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out", type=Path, help="Markdown destination (defaults to the run directory)")
    args = p.parse_args()
    root = Path(args.runs_root)
    out = args.out or root / "results_report.md"
    rows, statuses, groups = [], [], defaultdict(list)
    classification_rows, classification_groups = [], defaultdict(list)
    for status_file in sorted(root.rglob("status.json")):
        folder = status_file.parent
        status = json.loads(status_file.read_text())
        statuses.append((str(folder.relative_to(root)), status["status"], status.get("reason", "")))
        if status["status"] != "completed" or not (folder / "metrics.json").exists():
            continue
        cfg = load_config(folder / "run_config.yaml")
        metrics = json.loads((folder / "metrics.json").read_text())
        # Seed aggregation only for identical data, hyperparameters, and protocol.
        settings = {k: v for k, v in cfg.items() if k not in {"seed", "runs_root", "id"}}
        provenance = json.loads((folder / "checkpoint_info.json").read_text())
        source = json.loads((folder / "source_snapshot.json").read_text())
        group_id = object_hash({"settings": settings, "manifest": status["manifest_sha256"],
                                "source": source["sha256"], "pretraining": provenance})[:16]
        if metrics.get('task') in {'condition_classification', 'bag_classification', 'pace_classification'}:
            values = metrics['overall']
            record = {'experiment': cfg['id'], 'task': metrics['task'], 'seed': cfg['seed'],
                      'group_id': group_id, 'manifest_sha256': status['manifest_sha256'],
                      'test_recording_set_sha256': status.get('test_recording_set_sha256', 'legacy_unknown'),
                      **{k: values[k] for k in ('recordings', 'accuracy', 'balanced_accuracy', 'macro_f1')}}
            classification_rows.append(record)
            classification_groups[(cfg['id'], metrics['task'], group_id)].append(record)
            continue
        for comparison, values in metrics["comparisons"].items():
            if values["status"] != "ok":
                continue
            record = {
                "experiment": cfg["id"], "seed": cfg["seed"], "comparison": comparison,
                "group_id": group_id, "rank1": values["rank1"], "rank5": values["rank5"], "mAP": values["mAP"],
                "roc_auc": values.get("verification", {}).get("roc_auc"), "eer": values.get("verification", {}).get("eer"),
                "wall_seconds": status["wall_seconds"], "peak_vram_bytes": status.get("peak_vram_bytes"),
                "benchmark_eligible": status.get("benchmark_eligible", False),
                "manifest_sha256": status["manifest_sha256"],
            }
            rows.append(record)
            groups[(cfg["id"], group_id, comparison, record["benchmark_eligible"])].append(record)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "seed", "comparison", "group_id", "rank1", "rank5", "mAP", "roc_auc", "eer",
              "wall_seconds", "peak_vram_bytes", "benchmark_eligible", "manifest_sha256"]
    with out.with_name("results_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Ergebnisbericht", "", "Nur Metriken aus abgeschlossenen Läufen. Werte im Bereich 0–1.", "",
             "| Experiment | Vergleich | Seeds | Rank-1 Mittel ± SD | mAP Mittel ± SD | A100 80 GB |",
             "|---|---|---:|---:|---:|---|"]
    for (name, group, condition, eligible), values in sorted(groups.items()):
        r1 = [v["rank1"] for v in values]
        ap = [v["mAP"] for v in values]
        sd1 = f"{np.std(r1, ddof=1):.4f}" if len(values) > 1 else "n/a"
        sda = f"{np.std(ap, ddof=1):.4f}" if len(values) > 1 else "n/a"
        lines.append(f"| {name} ({group}) | {condition} | {len(values)} | {np.mean(r1):.4f} ± {sd1} | {np.mean(ap):.4f} ± {sda} | {eligible} |")
    if not rows:
        lines += ["", "Keine abgeschlossenen Re-ID-Ergebnisse in diesem Run-Verzeichnis."]
    if classification_rows:
        with out.with_name('classification_summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(classification_rows[0]))
            writer.writeheader()
            writer.writerows(classification_rows)
        lines += ['', '## Klassifikation', '',
                  'Aufnahmeweise Auswertung; Checkpoint-Auswahl anhand Validation-Macro-F1.',
                  'V3: Maskenmodelle können weniger Aufnahmen nutzen. Testumfang und Aufnahme-Hash prüfen; unterschiedliche Mengen sind kein kontrollierter Architekturvergleich.',
                  'Bag-Hauptprotokoll: normal versus bag; fast wird ausgeschlossen. Keine Aussage über schnelle Personen mit Rucksack.', '',
                  '| Experiment | Aufgabe | Gruppe | Testaufnahmen | Testmenge | Seeds | Accuracy | Balanced Accuracy | Macro-F1 |',
                  '|---|---|---|---:|---|---:|---:|---:|---:|']
        for (name, task, group), values in sorted(classification_groups.items()):
            cells = []
            for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
                scores = [r[metric] for r in values]
                sd = f'{np.std(scores, ddof=1):.4f}' if len(scores) > 1 else 'n/a'
                cells.append(f'{np.mean(scores):.4f} ± {sd}')
            lines.append(f"| {name} | {task} | {group} | {values[0]['recordings']} | {values[0]['test_recording_set_sha256'][:12]} | {len(values)} | " + ' | '.join(cells) + ' |')
    lines += ["", "| Lauf | Status | Grund |", "|---|---|---|"]
    lines.extend(f"| {name} | {status} | {reason.replace('|', '/').replace(chr(10), ' ')} |" for name, status, reason in statuses)
    lines += ["", "Identische group_id bedeutet gleiche Daten, Hyperparameter und Auswertung (Seed ausgenommen).",
              "Die Checkpoint-Auswahl erfolgt auf Validation. Testwerte dürfen keine Modell-/Hyperparameterauswahl steuern.",
              "Bei kleinen Galerien ist Rank-5 wenig aussagekräftig. Bootstrap-Intervalle stehen in metrics.json.", ""]
    out.write_text("\n".join(lines))
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, ax = plt.subplots(figsize=(max(6, len(groups) * .6), 4))
        names = [f"{k[0]}\n{k[2]}" for k in groups]
        means = [np.mean([r["rank1"] for r in group]) for group in groups.values()]
        ax.bar(np.arange(len(names)), means)
        ax.set_xticks(np.arange(len(names)), names, rotation=60, ha="right")
        ax.set(ylim=(0, 1), ylabel="Rank-1 (mean across seeds)")
        figure.tight_layout()
        figure.savefig(out.with_name("rank1_comparison.png"), dpi=180)
        plt.close(figure)
    print(out)


if __name__ == "__main__":
    main()
