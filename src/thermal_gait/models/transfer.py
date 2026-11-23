"""Official FoundationGait/BiggerGait networks with explicit thermal transfer."""
from __future__ import annotations

import copy
import pickle
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .opengait import COMMIT, MODELS, official_class, initialize_network
from thermal_gait.utils import BlockedExperiment, file_hash, git_info


def verified_weights(spec):
    """Only pinned, hashed weights; never silently fall back to random parameters."""
    if not spec or not re.fullmatch(r"[0-9a-f]{64}", spec.get("sha256", "")):
        raise BlockedExperiment("Transfer requires a checkpoint specification with SHA256")
    if spec.get("path"):
        path = Path(spec["path"])
        if not path.exists():
            raise BlockedExperiment(f"Missing transfer checkpoint: {path}")
    else:
        from huggingface_hub import hf_hub_download
        if not re.fullmatch(r"[0-9a-f]{40}", spec.get("revision", "")):
            raise ValueError("Checkpoint revision must be a full commit")
        try:
            path = Path(hf_hub_download(repo_id=spec["repo_id"], filename=spec["filename"],
                                       revision=spec["revision"]))
        except OSError as exc:
            raise BlockedExperiment(f"Checkpoint unavailable: {exc}") from exc
    if file_hash(path) != spec["sha256"]:
        raise ValueError("Transfer checkpoint checksum mismatch")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except pickle.UnpicklingError as exc:
        raise BlockedExperiment("Official checkpoint is not weights-only compatible; no unsafe fallback") from exc
    state = state.get("model", state)
    return {key.removeprefix("module."): value for key, value in state.items()}


def convert_dino_keys(state):
    """Convert the original DINOv2-S tensor names/QKV layout to Hugging Face."""
    result = {}
    embeddings = {"cls_token": "cls_token", "mask_token": "mask_token", "pos_embed": "position_embeddings",
                  "patch_embed.proj.weight": "patch_embeddings.projection.weight",
                  "patch_embed.proj.bias": "patch_embeddings.projection.bias"}
    block_names = {"norm1": "norm1", "norm2": "norm2", "attn.proj": "attention.output.dense",
                   "ls1.gamma": "layer_scale1.lambda1", "ls2.gamma": "layer_scale2.lambda1",
                   "mlp.fc1": "mlp.fc1", "mlp.fc2": "mlp.fc2"}
    for key, value in state.items():
        if key in embeddings:
            result["embeddings." + embeddings[key]] = value
        elif key in {"norm.weight", "norm.bias"}:
            result[key.replace("norm.", "layernorm.", 1)] = value
        elif key.startswith("blocks."):
            _, index, suffix = key.split(".", 2)
            prefix = f"encoder.layer.{index}."
            if suffix.startswith("attn.qkv."):
                q, k, v = value.chunk(3, dim=0)
                for name, tensor in zip(["query", "key", "value"], [q, k, v]):
                    result[prefix + f"attention.attention.{name}.{suffix.rsplit('.', 1)[1]}"] = tensor
            else:
                for source, target in block_names.items():
                    if suffix == source or suffix.startswith(source + "."):
                        result[prefix + target + suffix[len(source):]] = value
                        break
                else:
                    raise ValueError(f"Unsupported DINOv2 parameter: {key}")
        else:
            raise ValueError(f"Unsupported DINOv2 parameter: {key}")
    return result


def load_transfer(network, kind, state):
    current = network.state_dict()
    if kind == "foundationgait":
        # SSL checkpoint contains teacher + student. Only the complete teacher transfers.
        teacher = {key[len("teacher_backbone."):]: value for key, value in state.items()
                   if key.startswith("teacher_backbone.")}
        if not teacher:
            raise ValueError("FoundationGait checkpoint lacks teacher_backbone")
        network.teacher_backbone.load_state_dict(teacher, strict=True)
        return {"teacher_tensors": len(teacher), "new_heads": ["FCs", "BNNecks"]}
    renamed = {}
    dino = {key[len("Backbone."):]: value for key, value in state.items() if key.startswith("Backbone.")}
    # The published CCPG Group checkpoint uses the original DINOv2 naming.
    if "blocks.0.attn.qkv.weight" in dino:
        dino = convert_dino_keys(dino)
    for key, value in state.items():
        if key.startswith(("Backbone.", "loss_aggregator.")):
            continue
        key = key.replace("Gait_Net.Gait_Net_1.", "Gait_Net.real_gait.0.")
        key = key.replace("Gait_Net.Gait_Net_2.", "Gait_Net.real_gait.1.")
        renamed[key] = value
    renamed.update({"Backbone." + key: value for key, value in dino.items()})
    classifier = {key for key in current if key.endswith(".BNNecks.fc_bin")}
    renamed = {key: value for key, value in renamed.items() if key not in classifier}
    missing = set(current) - set(renamed) - classifier
    extra = set(renamed) - set(current)
    if missing or extra:
        raise ValueError(f"Incomplete BiggerGait transfer: missing={sorted(missing)}, extra={sorted(extra)}")
    # Shared heads have duplicate state_dict names. Reject inconsistent copies.
    for key, value in renamed.items():
        match = re.match(r"Gait_Net.Gait_List.(\d+)\.(.*)", key)
        if match:
            index, suffix = int(match[1]), match[2]
            head = index // (network.num_FPN // network.Gait_Net.head_num)
            if not torch.equal(value, renamed[f"Gait_Net.real_gait.{head}.{suffix}"]):
                raise ValueError("BiggerGait checkpoint has inconsistent shared head tensors")
    network.load_state_dict(renamed, strict=False)  # Remaining keys are exactly new identity classifiers.
    return {"loaded_tensors": len(renamed), "new_classifier_tensors": sorted(classifier),
            "conversion": "original DINOv2 QKV to HF; Gait_Net_1/2 to real_gait.0/1"}


class GaitTransferModel(nn.Module):
    def __init__(self, cfg, classes, load_pretrained=True):
        super().__init__()
        self.kind = cfg["name"]
        root = Path(cfg.get("repo", "external/OpenGait")).resolve()
        info = git_info(root, tracked_only=True)
        if info["commit"] != COMMIT or info["dirty"]:
            raise BlockedExperiment(f"Need clean OpenGait checkout at {COMMIT}; run scripts/setup_opengait.py")
        _, _, source_config = MODELS[self.kind]
        official = yaml.safe_load((root / "configs" / source_config).read_text())
        model_cfg = copy.deepcopy(official["model_cfg"])
        model_cfg["SeparateBNNecks"]["class_num"] = classes
        if self.kind == "foundationgait":
            # Small P×K thermal batches cannot satisfy the original eight crop groups.
            model_cfg["crop_list"] = [1]
        cls = official_class(root, self.kind)
        network = cls.__new__(cls)
        nn.Module.__init__(network)
        network.cfgs = {"model_cfg": model_cfg}
        network.build_network(model_cfg)
        initialize_network(network)
        if self.kind == "biggergait":
            from transformers import Dinov2Config, Dinov2Model
            # Exact published DINOv2-S architecture. We load its tensors from the
            # complete BiggerGait checkpoint, including the learned mask branch.
            network.Backbone = Dinov2Model(Dinov2Config(
                hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                mlp_ratio=4, image_size=518, patch_size=14, layerscale_value=1.0,
            ))
        self.network = network
        self.provenance = {
            "name": self.kind, "opengait_commit": COMMIT, "source_config": source_config,
            "model_cfg": model_cfg, "checkpoint": cfg.get("transfer_checkpoint"),
            "protocol": "thermal transfer with common trainer; not upstream benchmark reproduction",
            "encoder_mode": cfg.get("encoder_mode", "frozen"),
        }
        if load_pretrained:
            self.provenance["transfer"] = load_transfer(network, self.kind, verified_weights(cfg.get("transfer_checkpoint")))
        self.frozen_modules = []
        mode = cfg.get("encoder_mode", "frozen")
        if self.kind == "foundationgait":
            if mode not in {"frozen", "last_block", "full"}:
                raise ValueError(f"Unsupported FoundationGait encoder mode: {mode}")
            teacher = network.teacher_backbone
            if mode == "frozen":
                self.frozen_modules.append(teacher)
            elif mode == "last_block":
                self.frozen_modules.extend(getattr(teacher, f"layer{i}") for i in range(4))
            # Predictor is pretraining-only and absent from the finetune forward.
            self.frozen_modules.append(teacher.predictor)
        else:
            if mode not in {"frozen", "full"}:
                raise ValueError("BiggerGait mode must be frozen (feature extractor) or full (gait heads)")
            self.frozen_modules.extend([network.Backbone, network.Mask_Branch])
            if mode == "frozen":
                self.frozen_modules.extend([network.HumanSpace_Conv, network.Gait_Net])
        for module in self.frozen_modules:
            module.requires_grad_(False)
            module.eval()
        if self.kind == "biggergait" and mode == "frozen":
            for head in network.Gait_Net.real_gait:
                head.BNNecks.fc_bin.requires_grad_(True)
        self.provenance["input"] = ("silhouette 64x44; single full-body crop" if self.kind == "foundationgait"
                                    else "nonzero thermal foreground crop; aspect-preserving 448x224; RGB replication; ImageNet normalization")
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 1, 3, 1, 1), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        for module in self.frozen_modules:
            module.eval()
        return self

    def forward(self, x):
        labels = torch.zeros(len(x), device=x.device, dtype=torch.long)
        if self.kind == "foundationgait":
            if x.shape[-2:] != (64, 44):
                raise ValueError("FoundationGait expects 64x44 silhouettes")
            if self.training and len(x) % 2:
                raise ValueError("Official FoundationGait crop encoder requires even training batches")
            inputs = x[:, :, 0]
        else:
            n, t = x.shape[:2]
            frames = []
            for frame in x.flatten(0, 1):
                ys, xs = torch.where(frame[0] > 0)
                if not len(ys):
                    raise ValueError("BiggerGait received an empty thermal foreground")
                crop = frame[:, int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                h, w = crop.shape[-2:]
                scale = min(448 / h, 224 / w)
                nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
                resized = F.interpolate(crop[None], (nh, nw), mode="bilinear", align_corners=False)[0]
                dh, dw = 448 - nh, 224 - nw
                frames.append(F.pad(resized, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)))
            frames = torch.stack(frames)
            inputs = (frames.reshape(n, t, 1, 448, 224).expand(-1, -1, 3, -1, -1) - self.mean) / self.std
        # Upstream BiggerGait calculates all BN-neck logits in eval mode but
        # drops them from its Re-ID return dictionary. Capture those same trained
        # heads without enabling training-mode batch statistics or dropout.
        captured, handles = [], []
        if self.kind == 'biggergait' and not self.training:
            # Shared heads run once per feature group. Preserve the upstream call order.
            def capture(module, args, result):
                captured.append(result[1])
            for head in self.network.Gait_Net.real_gait:
                handles.append(head.BNNecks.register_forward_hook(capture))
        try:
            output = self.network(([inputs], labels, None, None, None))
        finally:
            for handle in handles:
                handle.remove()
        parts = output["inference_feat"]["embeddings"]
        features = output["training_feat"]
        logits = features.get('softmax', {}).get('logits')
        if handles:
            if len(captured) != self.network.Gait_Net.num_FPN:
                raise RuntimeError('BiggerGait did not return logits for every feature group')
            logits = torch.cat(captured, dim=-1)
        return {"embedding": F.normalize(F.normalize(parts.float(), dim=1).flatten(1), dim=1),
                "metric_embedding": features.get("triplet", {}).get("embeddings", parts),
                "logits": logits}
