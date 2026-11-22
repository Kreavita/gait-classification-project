from __future__ import annotations

import csv
import json
import os
import random
import re
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from thermal_gait.data.dataset import ClipDataset, IdentityBatchSampler
from thermal_gait.data.prepare import representation_starts
from thermal_gait.data.splits import validate_splits
from thermal_gait.evaluation.protocol import evaluate_embeddings, protocol_pairs
from thermal_gait.models import build_model
from thermal_gait.training.losses import model_loss
from thermal_gait.training.conditions import (TARGETS, CLASS_NAMES, is_classification, ConditionBatchSampler,
    ConditionHead, classification_loss, predict_probabilities, classification_metrics,
    fit_centroids, centroid_probabilities)
from thermal_gait.utils import BlockedExperiment, atomic_json, environment, file_hash, object_hash


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = False


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    atomic_json(path.with_suffix(".sha256.json"), {"sha256": file_hash(path)})


def load_checkpoint(path):
    path = Path(path)
    expected = json.loads(path.with_suffix(".sha256.json").read_text())["sha256"]
    if file_hash(path) != expected:
        raise ValueError("Checkpoint checksum mismatch")
    # Own trusted run checkpoints include Python/NumPy RNG and optimizer states.
    return torch.load(path, map_location="cpu", weights_only=False)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def code_fingerprint():
    root = Path(__file__).resolve().parents[3]
    files = [*root.glob("src/thermal_gait/**/*.py"), *root.glob("scripts/*.py"), root / "pyproject.toml"]
    hashes = {str(p.relative_to(root)): file_hash(p) for p in sorted(files) if p.exists()}
    return {"sha256": object_hash(hashes), "files": hashes}


def write_history(path, records, score_name="val_mAP"):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=["epoch", "loss", score_name, "lr"])
        output.writeheader()
        output.writerows(records)
    os.replace(temporary, path)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def device_for(cfg):
    requested = cfg.get("device", "cuda")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise BlockedExperiment("CUDA is unavailable. Execute on Coder; use --device cpu only for development tests.")
    device = torch.device(requested)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def use_bf16(cfg, device):
    if cfg["training"].get("precision", "bf16") not in {"bf16", "fp32"}:
        raise ValueError("Supported precision: bf16 or fp32")
    if cfg["training"].get("precision", "bf16") == "bf16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise BlockedExperiment("BF16 requested but unsupported; explicitly configure fp32")
        return True
    return False


def read_data(cfg):
    path = Path(cfg["data"]["manifest"])
    if not path.exists():
        raise BlockedExperiment(f"Missing prepared manifest: {path}. Run prepare_data.py first.")
    manifest = json.loads(path.read_text())
    rows = manifest["recordings"]
    validate_splits(rows)
    root = Path(cfg["data"]["cache_root"])
    for row in rows:
        if row["recipe_hash"] != manifest["recipe_hash"]:
            raise ValueError("Mixed preprocessing recipes")
        target = root / row["cache_path"]
        if not target.exists():
            raise BlockedExperiment(f"Missing cache: {target}")
        if file_hash(target) != row["cache_sha256"]:
            raise ValueError(f"Cache checksum changed: {target}")
    if cfg['data']['representation'] in {'silhouette', 'context'}:
        eligible = [r for r in rows if 'mask_valid_indices' not in r or len(representation_starts(
            r, cfg['data']['representation'], cfg['data']['clip_length'], cfg['data'].get('stride', 1)))]
        if len(eligible) != len(rows):
            print(f"{cfg['data']['representation']}: excluded {len(rows) - len(eligible)} recordings without a valid mask clip; thermal cohort unchanged", flush=True)
        rows = eligible
        validate_splits(rows)
    subsets = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    if cfg["data"].get("train_conditions"):
        subsets["train"] = [r for r in subsets["train"] if r["condition"] in cfg["data"]["train_conditions"]]
    if is_classification(cfg):
        default_conditions = ['normal', 'bag'] if cfg['task'] == 'bag_classification' else list(TARGETS[cfg['task']])
        conditions = cfg['data'].get('include_conditions', default_conditions)
        if not conditions or set(conditions) - set(TARGETS[cfg['task']]):
            raise ValueError('Unknown or empty classification condition selection')
        subsets = {split: [r for r in rows if r['condition'] in conditions] for split, rows in subsets.items()}
        required = set(TARGETS[cfg['task']][c] for c in conditions)
        if required != set(CLASS_NAMES[cfg['task']].values()):
            raise ValueError('Condition selection must include every target class')
        for split, rows in subsets.items():
            present = {TARGETS[cfg['task']][r['condition']] for r in rows}
            if present != required:
                raise BlockedExperiment(f'Missing target class in {split}')
            if len({r['person_id'] for r in rows}) < 2:
                raise BlockedExperiment(f'Need at least two people in {split} after condition filtering')
        return subsets, file_hash(path)
    for split in ["val", "test"]:
        usable = False
        for _, gallery, queries, allowed in protocol_pairs(subsets[split], cfg["evaluation"]):
            usable |= any(allowed[i, j] and subsets[split][q]["person_id"] == subsets[split][g]["person_id"]
                          for i, q in enumerate(queries) for j, g in enumerate(gallery))
        if not usable:
            raise BlockedExperiment(f"No independent positive pairs in {split}; dataset/protocol coverage insufficient")
    return subsets, file_hash(path)


def dataset_for(rows, cfg, training=False, labels=None):
    return ClipDataset(
        rows, cfg["data"]["cache_root"], cfg["data"]["representation"],
        cfg["data"]["clip_length"], cfg["data"].get("stride", 1), training=training,
        eval_clips=cfg["data"].get("eval_clips", 4), labels=labels, seed=cfg["seed"],
        label_field="condition" if is_classification(cfg) else "person_id",
    )


@torch.no_grad()
def extract_embeddings(model, dataset, cfg, device, bf16):
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg["training"].get("eval_batch_size", 8),
                        num_workers=cfg["data"].get("workers", 0), pin_memory=device.type == "cuda")
    collected = [[] for _ in dataset.rows]
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            output = model(batch["frames"].to(device, non_blocking=True))["embedding"]
        for idx, embedding in zip(batch["row_index"].tolist(), output.float().cpu().numpy()):
            collected[idx].append(embedding)
    embeddings = np.stack([np.mean(values, axis=0) for values in collected])
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(embeddings).all() or (norms < 1e-12).any():
        raise ValueError("Invalid embedding encountered during extraction")
    return embeddings / norms


def write_metrics(run_dir, metrics):
    atomic_json(run_dir / "metrics.json", metrics)
    if metrics.get('task') in TARGETS:
        with (run_dir / 'classification_by_class.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['class', 'support', 'precision', 'recall', 'f1'])
            writer.writeheader()
            writer.writerows({'class': name, **values} for name, values in metrics['overall']['per_class'].items())
        return
    with (run_dir / "metrics_by_condition.csv").open("w", newline="") as f:
        keys = ["comparison", "status", "rank1", "rank5", "mAP", "roc_auc", "eer", "valid_queries", "skipped_queries"]
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for name, row in metrics["comparisons"].items():
            flat = {**row, **row.get("verification", {}), "comparison": name}
            writer.writerow({key: flat.get(key) for key in keys})


def run(cfg, resume=False, smoke=False):
    if cfg.get('task', 'reid') not in {'reid', *TARGETS}:
        raise ValueError('Unknown task')
    classification = is_classification(cfg)
    score_name = 'val_macro_f1' if classification else 'val_mAP'
    score_metric = 'classification/validation_macro_f1' if classification else 'retrieval/validation_mAP'
    if classification and cfg['training'].get('triplet_weight', 0) != 0:
        raise ValueError('Classification uses cross-entropy only; set triplet_weight=0')
    for path in [cfg["runs_root"], cfg["data"]["manifest"], cfg["data"]["cache_root"]]:
        if re.search(r"\$\{[A-Za-z_]\w*\}", path):
            raise ValueError("Set RUNS_ROOT and CACHE_ROOT before running an experiment")
    run_dir = Path(cfg["runs_root"]) / f"{cfg['id']}_seed{cfg['seed']}" / ("smoke" if smoke else "full")
    config_hash = object_hash(cfg)
    if (run_dir / "run_config.yaml").exists() and not resume:
        raise ValueError(f"Run already exists: {run_dir}. Use --resume or a different id/runs_root.")
    if resume and (run_dir / "run_config.yaml").exists():
        saved_cfg = yaml.safe_load((run_dir / "run_config.yaml").read_text())
        if object_hash(saved_cfg) != config_hash:
            raise ValueError("Resume configuration differs from the saved run")
        if (run_dir / "source_snapshot.json").exists() and (run_dir / "data_provenance.json").exists():
            source_file = run_dir / "source_snapshot.json"
            if json.loads(source_file.read_text())["sha256"] != code_fingerprint()["sha256"]:
                raise ValueError("Resume source code differs from the saved run")
            provenance = json.loads((run_dir / "data_provenance.json").read_text())
            if file_hash(cfg["data"]["manifest"]) != provenance["manifest_sha256"]:
                raise ValueError("Resume dataset differs from the saved run")
            read_data(cfg)  # Reject cache mutations before touching existing run artifacts.
    run_dir.mkdir(parents=True, exist_ok=True)
    # One process per run; stale locks after SIGKILL must be inspected and removed manually.
    lock_path = run_dir / ".running.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(lock_fd, str(os.getpid()).encode())
    os.close(lock_fd)
    start = time.monotonic()
    writer = None
    env = None
    device = None
    manifest_hash = None
    previous_seconds = 0.0
    interrupted = False
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    try:
        if (run_dir / "run_config.yaml").exists():
            previous = json.loads((run_dir / "status.json").read_text())
            previous_seconds = previous.get("wall_seconds", 0)
            if previous["status"] == "completed" or (smoke and previous["status"] == "ready"):
                return run_dir
        (run_dir / "run_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
        atomic_json(run_dir / "status.json", {"status": "running", "phase": "setup"})
        if cfg["model"].get("blocker"):
            raise BlockedExperiment(cfg["model"]["blocker"])
        env = environment()
        atomic_json(run_dir / "environment.json", env)
        source = code_fingerprint()
        atomic_json(run_dir / "source_snapshot.json", source)
        frozen = subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True)
        (run_dir / "requirements.freeze.txt").write_text(frozen)
        device = device_for(cfg)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            env["gpu"] = torch.cuda.get_device_name(device)
            env["gpu_memory_bytes"] = torch.cuda.get_device_properties(device).total_memory
        env["selected_device"] = str(device)
        atomic_json(run_dir / "environment.json", env)
        bf16 = use_bf16(cfg, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        seed_everything(cfg["seed"], cfg["training"].get("deterministic", True))
        subsets, manifest_hash = read_data(cfg)
        labels = TARGETS[cfg['task']] if classification else {
            p: i for i, p in enumerate(sorted({r["person_id"] for r in subsets["train"]}))}
        classes = len(set(labels.values()))
        atomic_json(run_dir / "data_provenance.json", {
            "manifest_sha256": manifest_hash,
            "task": cfg.get('task', 'reid'),
            "label_mapping": labels,
            "training_identities": sorted({r['person_id'] for r in subsets['train']}) if classification else labels,
            "recording_counts": {k: len(v) for k, v in subsets.items()},
            "input_representation": cfg['data']['representation'],
            "selected_recordings": {k: [r['sequence_id'] for r in v] for k, v in subsets.items()},
            "protocol_sha256": object_hash(cfg["evaluation"]),
        })
        latest = run_dir / "latest.pt"
        state = load_checkpoint(latest) if resume and latest.exists() else None
        if state and (state["config_hash"] != config_hash or state["manifest_sha256"] != manifest_hash
                      or state["source_sha256"] != source["sha256"]):
            raise ValueError("Checkpoint configuration, source code or dataset differs")
        model_cfg = dict(cfg["model"])
        if state and state["provenance"].get("resolved_revision"):
            model_cfg["revision"] = state["provenance"]["resolved_revision"]
        model = build_model(model_cfg, classes, cfg["data"]["clip_length"], load_pretrained=state is None).to(device)
        if classification and model_cfg.get('condition_head_dim'):
            model = ConditionHead(model, model_cfg['condition_head_dim'], classes).to(device)
        if state:
            model.provenance = state["provenance"]
        atomic_json(run_dir / "checkpoint_info.json", model.provenance)
        val_dataset = dataset_for(subsets["val"], cfg)
        test_dataset = dataset_for(subsets["test"], cfg)
        params = [p for p in model.parameters() if p.requires_grad]
        centroids = None
        if classification and not params:
            train_features = extract_embeddings(model, dataset_for(subsets['train'], cfg), cfg, device, bf16)
            centroids = fit_centroids(train_features, subsets['train'], cfg['task'])
            np.savez_compressed(run_dir / 'class_centroids.npz', centroids=centroids)
            val_features = extract_embeddings(model, val_dataset, cfg, device, bf16)
            atomic_json(run_dir / 'validation_metrics.json', classification_metrics(
                centroid_probabilities(val_features, centroids), subsets['val'], cfg['task']))
        if params:
            training = cfg["training"]
            train_dataset = dataset_for(subsets["train"], cfg, training=True, labels=labels)
            sampler = (ConditionBatchSampler(subsets['train'], training.get('batch_size', 8),
                       training['steps_per_epoch'], cfg['seed'], labels) if classification else
                       IdentityBatchSampler(subsets['train'], training['identities_per_batch'],
                                           training['recordings_per_identity'], training['steps_per_epoch'], cfg['seed']))
            loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=cfg["data"].get("workers", 0),
                                pin_memory=device.type == "cuda")
            optimizer_cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}[training["optimizer"]]
            options = {"lr": training["lr"], "weight_decay": training.get("weight_decay", 0.0)}
            if training["optimizer"] == "sgd":
                options["momentum"] = training.get("momentum", .9)
            optimizer = optimizer_cls(params, **options)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"])
            first_epoch, best_score = 0, -1.0
            if state:
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                restore_rng(state["rng"])
                first_epoch, best_score = state["next_epoch"], state["best_score"]
            writer = SummaryWriter(str(run_dir / "tensorboard"), purge_step=first_epoch if state else None)
            history_path = run_dir / "training_history.csv"
            history = state.get("history", []) if state else []
            write_history(history_path, history, score_name)
            for epoch in range(first_epoch, first_epoch + 1 if smoke else training["epochs"]):
                sampler.epoch = epoch
                model.train()
                optimizer.zero_grad(set_to_none=True)
                losses = []
                accumulation = training.get("accumulation_steps", 1)
                if accumulation < 1:
                    raise ValueError("accumulation_steps must be positive")
                total_batches = 1 if smoke else len(loader)
                for step, batch in enumerate(loader):
                    if step >= total_batches:
                        break
                    x = batch["frames"].to(device, non_blocking=True)
                    target = batch["label"].to(device, non_blocking=True)
                    group_start = (step // accumulation) * accumulation
                    group_size = min(accumulation, total_batches - group_start)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                        output = model(x)
                        loss, _ = (classification_loss(output, target, training, classes) if classification else
                                   model_loss(output, target, training))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite loss")
                    (loss / group_size).backward()
                    if (step + 1) % accumulation == 0 or step + 1 == total_batches:
                        torch.nn.utils.clip_grad_norm_(params, training.get("gradient_clip", 1.0), error_if_nonfinite=True)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    losses.append(float(loss.detach()))
                if smoke:
                    model.eval()
                    with torch.no_grad():
                        output = model(x[:1] if classification else x)
                        check = output['embedding']
                    if classification:
                        logits = output.get('logits')
                        if logits is None or logits.ndim not in (2, 3) or logits.shape[:2] != (1, classes):
                            raise ValueError('Classification smoke requires eval logits for a single clip')
                        if not torch.isfinite(logits).all():
                            raise FloatingPointError('Non-finite smoke classification logits')
                    if not torch.isfinite(check).all():
                        raise FloatingPointError("Non-finite smoke embeddings")
                    break
                if classification:
                    probabilities = predict_probabilities(model, val_dataset, cfg, device, bf16)
                    val_metrics = classification_metrics(probabilities, subsets['val'], cfg['task'])
                    score = val_metrics['overall']['macro_f1']
                else:
                    embeddings = extract_embeddings(model, val_dataset, cfg, device, bf16)
                    val_metrics = evaluate_embeddings(embeddings, subsets["val"], cfg["evaluation"])
                    score = val_metrics["selection_mAP"]
                if score is None:
                    raise BlockedExperiment("Validation has no evaluable comparison")
                improved = score > best_score
                best_score = max(best_score, score)
                scheduler.step()
                history.append({"epoch": epoch, "loss": float(np.mean(losses)), score_name: score, "lr": scheduler.get_last_lr()[0]})
                checkpoint = {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "rng": rng_state(), "next_epoch": epoch + 1, "best_score": best_score,
                    "config_hash": config_hash, "manifest_sha256": manifest_hash, "provenance": model.provenance,
                    "source_sha256": source["sha256"], "history": history,
                }
                if improved:
                    save_checkpoint(run_dir / "best.pt", checkpoint)
                    atomic_json(run_dir / "validation_metrics.json", val_metrics)
                save_checkpoint(latest, checkpoint)
                write_history(history_path, history, score_name)
                writer.add_scalar("loss/train", np.mean(losses), epoch)
                writer.add_scalar(score_metric, score, epoch)
                writer.flush()
                print(f"{cfg['id']} epoch {epoch + 1}/{training['epochs']} loss={np.mean(losses):.4f} {score_name}={score:.4f}", flush=True)
            if not smoke:
                model.load_state_dict(load_checkpoint(run_dir / "best.pt")["model"])
        if not smoke:
            if classification:
                if centroids is not None:
                    features = extract_embeddings(model, test_dataset, cfg, device, bf16)
                    probabilities = centroid_probabilities(features, centroids)
                else:
                    probabilities = predict_probabilities(model, test_dataset, cfg, device, bf16)
                metrics = classification_metrics(probabilities, subsets['test'], cfg['task'])
                np.savez_compressed(run_dir / 'test_probabilities.npz', probabilities=probabilities)
                atomic_json(run_dir / 'test_predictions.json', [
                    {'sequence_id': r['sequence_id'], 'person_id': r['person_id'],
                     'condition': r['condition'], 'target': labels[r['condition']],
                     'predicted': int(p.argmax()), 'probabilities': p.tolist()}
                    for r, p in zip(subsets['test'], probabilities)])
            else:
                embeddings = extract_embeddings(model, test_dataset, cfg, device, bf16)
                metrics = evaluate_embeddings(embeddings, subsets["test"], cfg["evaluation"],
                                              cfg["evaluation"].get("bootstrap_repetitions", 1000), cfg["seed"])
                if metrics["selection_mAP"] is None:
                    raise BlockedExperiment("Test evaluation has no valid comparison")
                np.savez_compressed(run_dir / "test_embeddings.npz", embeddings=embeddings)
            atomic_json(run_dir / "test_recordings.json", subsets["test"])
            write_metrics(run_dir, metrics)
        else:
            if not params:
                extract_embeddings(model, val_dataset, cfg, device, bf16)
        status = {"status": "ready" if smoke else "completed", "phase": "smoke" if smoke else "evaluated",
                  "benchmark_eligible": bool(not smoke and device.type == "cuda" and "A100" in env.get("gpu", "")
                                             and env.get("gpu_memory_bytes", 0) > 75_000_000_000),
                  "manifest_sha256": manifest_hash, "config_hash": config_hash}
        status['test_recording_set_sha256'] = object_hash(sorted(r['sequence_id'] for r in subsets['test']))
    except BlockedExperiment as exc:
        status = {"status": "blocked", "reason": str(exc)}
        print(f"BLOCKED {cfg['id']}: {exc}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        status = {"status": "failed", "reason": "Interrupted; resume replays from last completed epoch"}
    except Exception as exc:
        status = {"status": "failed", "reason": str(exc)}
        (run_dir / "error.log").write_text(traceback.format_exc())
        print(f"FAILED {cfg['id']}: {exc}", flush=True)
    finally:
        if writer:
            writer.close()
        signal.signal(signal.SIGTERM, old_sigterm)
        lock_path.unlink(missing_ok=True)
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
        status["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device)
    status["wall_seconds"] = previous_seconds + time.monotonic() - start
    atomic_json(run_dir / "status.json", status)
    if interrupted:
        raise KeyboardInterrupt
    return run_dir
