import copy
import json
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from thermal_gait.training import runner
from thermal_gait.utils import atomic_json, file_hash, load_config


class TinySequenceModel(nn.Module):
    """Synthetic test model only, not an experiment architecture."""
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 8 * 8, 16), nn.Dropout(.2))
        self.classifier = nn.Linear(16, 4)
        self.provenance = {"name": "synthetic_test_fixture"}

    def forward(self, x):
        embedding = F.normalize(self.head(x), dim=1)
        return {"embedding": embedding, "logits": self.classifier(embedding)}


def test_default_cuda_device_is_resolved_before_selecting_it(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert runner.device_for({"device": "cuda"}) == torch.device("cuda:1")
    assert runner.device_for({"device": "cuda:0"}) == torch.device("cuda:0")
    assert runner.device_for({"device": "cpu"}) == torch.device("cpu")


@pytest.fixture
def synthetic_config(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    rng = np.random.default_rng(123)
    rows = []
    for identity in range(8):
        split = "train" if identity < 4 else ("val" if identity < 6 else "test")
        for condition in ["normal", "bag"]:
            name = f"person{identity}_{condition}"
            path = root / (name + ".npz")
            images = rng.integers(0, 256, (8, 8, 8), dtype=np.uint8)
            np.savez_compressed(path, thermal=images, silhouette=images, frame_indices=np.arange(8))
            rows.append({
                "person_id": f"p{identity}", "source_recording_id": name, "sequence_id": name,
                "content_fingerprint": name, "condition": condition, "environment": "indoor", "split": split,
                "recipe_hash": "synthetic", "cache_path": path.name, "cache_sha256": file_hash(path),
                "frame_indices": list(range(8)),
            })
    atomic_json(root / "split_manifest.json", {"recipe_hash": "synthetic", "recordings": rows})
    cfg = load_config("configs/base.yaml")
    cfg.update({"runs_root": str(tmp_path / "runs"), "device": "cpu", "id": "synthetic_test"})
    cfg["data"].update({"manifest": str(root / "split_manifest.json"), "cache_root": str(root),
                        "clip_length": 4, "eval_clips": 2, "workers": 0})
    cfg["training"].update({"precision": "fp32", "epochs": 2, "steps_per_epoch": 2,
                            "identities_per_batch": 2, "recordings_per_identity": 2})
    cfg["evaluation"]["bootstrap_repetitions"] = 20
    return cfg


def test_resume_matches_uninterrupted_training_and_test_is_final_only(synthetic_config, monkeypatch):
    monkeypatch.setattr(runner, "build_model", lambda *a, **k: TinySequenceModel())
    monkeypatch.setattr(runner, "environment", lambda: {
        "cuda_available": True, "gpu": "NVIDIA A100", "gpu_memory_bytes": 80_000_000_000,
    })
    cfg = synthetic_config
    reference = runner.run(cfg)
    assert json.loads((reference / "status.json").read_text())["status"] == "completed"
    expected = runner.load_checkpoint(reference / "latest.pt")
    cfg2 = copy.deepcopy(cfg)
    cfg2["id"] = "resumed_test"
    original_save = runner.save_checkpoint

    def interrupt_after_first_epoch(path, state):
        original_save(path, state)
        if path.name == "latest.pt" and state["next_epoch"] == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, "save_checkpoint", interrupt_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        runner.run(cfg2)
    interrupted = Path(cfg2["runs_root"]) / "resumed_test_seed42/full"
    assert not (interrupted / "metrics.json").exists()
    assert not (interrupted / ".running.lock").exists()
    monkeypatch.setattr(runner, "save_checkpoint", original_save)
    actual_dir = runner.run(cfg2, resume=True)
    actual = runner.load_checkpoint(actual_dir / "latest.pt")
    assert actual["next_epoch"] == 2
    assert len(actual["history"]) == 2
    assert len((actual_dir / "training_history.csv").read_text().splitlines()) == 3
    for key in expected["model"]:
        assert torch.equal(expected["model"][key], actual["model"][key]), key
    assert (actual_dir / "metrics_by_condition.csv").exists()
    assert not json.loads((actual_dir / "status.json").read_text())["benchmark_eligible"]


def test_smoke_does_not_publish_test_metrics(synthetic_config, monkeypatch):
    monkeypatch.setattr(runner, "build_model", lambda *a, **k: TinySequenceModel())
    monkeypatch.setattr(runner, "environment", lambda: {
        "cuda_available": True, "gpu": "NVIDIA A100", "gpu_memory_bytes": 80_000_000_000,
    })
    path = runner.run(synthetic_config, smoke=True)
    status = json.loads((path / "status.json").read_text())
    assert status["status"] == "ready"
    assert not status["benchmark_eligible"]
    assert "peak_vram_bytes" not in status
    assert not (path / "metrics.json").exists()
    assert not (path / "best.pt").exists()


def test_data_tampering_is_rejected(synthetic_config):
    path = Path(synthetic_config["data"]["cache_root"]) / "person0_normal.npz"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        runner.read_data(synthetic_config)


def test_checkpoint_hash_is_checked(tmp_path):
    path = tmp_path / "latest.pt"
    runner.save_checkpoint(path, {"value": torch.ones(1)})
    assert runner.load_checkpoint(path)["value"].item() == 1
    with path.open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        runner.load_checkpoint(path)


def test_missing_requirement_is_blocked_and_later_runs_can_continue(synthetic_config):
    synthetic_config["model"]["blocker"] = "No pose files available"
    path = runner.run(synthetic_config)
    status = json.loads((path / "status.json").read_text())
    assert status["status"] == "blocked"
    assert not (path / "metrics.json").exists()


def test_incompatible_resume_preserves_existing_status(synthetic_config, monkeypatch):
    monkeypatch.setattr(runner, "build_model", lambda *a, **k: TinySequenceModel())
    path = runner.run(synthetic_config, smoke=True)
    status = (path / "status.json").read_bytes()
    changed = copy.deepcopy(synthetic_config)
    changed["training"]["lr"] *= 2
    with pytest.raises(ValueError, match="configuration differs"):
        runner.run(changed, resume=True, smoke=True)
    assert (path / "status.json").read_bytes() == status


def test_reporting_and_reevaluation_use_saved_metrics(synthetic_config, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "build_model", lambda *a, **k: TinySequenceModel())
    path = runner.run(synthetic_config)
    metrics = json.loads((path / "metrics.json").read_text())
    assert json.loads((path / "status.json").read_text())["status"] == "completed"
    report = tmp_path / "reports/report.md"
    subprocess.run([sys.executable, "scripts/aggregate_results.py", "--runs-root", synthetic_config["runs_root"],
                    "--out", str(report)], check=True, capture_output=True)
    with report.with_name("results_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert float(rows[0]["mAP"]) == metrics["comparisons"]["normal_to_bag"]["mAP"]
    assert report.with_name("rank1_comparison.png").exists()
    subprocess.run([sys.executable, "scripts/evaluate.py", "--run-dir", str(path)], check=True, capture_output=True)
    assert json.loads((path / "reevaluation.json").read_text()) == metrics
