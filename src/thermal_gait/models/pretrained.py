from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PretrainedModel(nn.Module):
    """Explicit RGB-to-thermal transfer variants using the checkpoint's normalization."""
    def __init__(self, cfg, classes, clip_length, load_pretrained=True):
        super().__init__()
        from transformers import (
            AutoImageProcessor, AutoConfig, AutoModel, VideoMAEForVideoClassification, VivitModel,
        )
        self.kind, self.mode = cfg["name"], cfg.get("encoder_mode", "frozen")
        if self.mode not in {"frozen", "full", "last_block"}:
            raise ValueError("Unknown encoder_mode")
        model_id, revision = cfg["model_id"], cfg.get("revision", "main")
        # Config/processor are small and also needed when restoring a trained checkpoint.
        options = {"revision": revision, "local_files_only": cfg.get("local_files_only", False)}
        config = AutoConfig.from_pretrained(model_id, **options)
        processor = AutoImageProcessor.from_pretrained(model_id, **options)
        resolved = getattr(config, "_commit_hash", None)
        if resolved:
            options["revision"] = resolved
        cls = {"videomae": VideoMAEForVideoClassification, "vivit": VivitModel, "dinov2": AutoModel}[self.kind]
        if load_pretrained:
            self.encoder = cls.from_pretrained(model_id, **options)
        else:
            self.encoder = cls.from_config(config) if self.kind == "dinov2" else cls(config)
        if self.kind == "videomae":
            self.encoder.classifier = nn.Identity()
        self.image_size = cfg.get("image_size", config.image_size) if self.kind == "dinov2" else config.image_size
        if self.kind in {"videomae", "vivit"} and clip_length != config.num_frames:
            raise ValueError(f"{self.kind} checkpoint expects {config.num_frames} frames, got {clip_length}")
        self.register_buffer("mean", torch.tensor(processor.image_mean).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(processor.image_std).view(1, 1, 3, 1, 1))
        self.offset = bool(getattr(processor, "offset", False))
        self.rescale = 255 * processor.rescale_factor if processor.do_rescale else 255.0
        self.do_normalize = processor.do_normalize
        self.last_block = None
        if self.mode != "full":
            self.encoder.requires_grad_(False)
            if self.mode == "last_block":
                backbone = self.encoder.videomae if self.kind == "videomae" else self.encoder
                self.last_block = backbone.encoder.layer[-1]
                self.last_block.requires_grad_(True)
        dim = cfg.get("embedding_dim", 256)
        self.head = nn.Sequential(nn.LayerNorm(config.hidden_size), nn.Linear(config.hidden_size, dim))
        self.classifier = nn.Linear(dim, classes)
        self.provenance = {
            "name": self.kind, "model_id": model_id, "requested_revision": revision,
            "resolved_revision": resolved, "encoder_mode": self.mode,
            "thermal_adaptation": "replicated grayscale, aspect-preserving crop, checkpoint normalization",
            "image_mean": processor.image_mean, "image_std": processor.image_std, "offset": self.offset,
            "rescale_from_unit": self.rescale, "do_normalize": self.do_normalize, "image_size": self.image_size,
        }

    def train(self, mode=True):
        super().train(mode)
        if self.mode != "full":
            self.encoder.eval()
            if self.last_block is not None:
                self.last_block.train(mode)
        return self

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = F.interpolate(x.flatten(0, 1), (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = x.reshape(b, t, c, self.image_size, self.image_size).expand(-1, -1, 3, -1, -1)
        x = x * self.rescale
        if self.offset:
            x = x - 1
        if self.do_normalize:
            x = (x - self.mean) / self.std
        with torch.set_grad_enabled(self.training and self.mode != "frozen" and torch.is_grad_enabled()):
            if self.kind == "videomae":
                features = self.encoder(pixel_values=x).logits
            elif self.kind == "vivit":
                features = self.encoder(pixel_values=x).last_hidden_state[:, 0]
            else:
                features = self.encoder(pixel_values=x.flatten(0, 1)).last_hidden_state[:, 0]
                features = features.reshape(b, t, -1).mean(1)
        embedding = F.normalize(self.head(features), dim=1)
        return {"embedding": embedding, "logits": self.classifier(embedding)}
