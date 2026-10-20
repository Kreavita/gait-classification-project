from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ImageBaseline(nn.Module):
    def __init__(self, static=False):
        super().__init__()
        self.static = static
        self.provenance = {"name": "static_frame" if static else "mean_image", "pretrained": False}

    def forward(self, x):
        x = x[:, 0] if self.static else x.mean(1)
        x = F.adaptive_avg_pool2d(x, (32, 22)).flatten(1)
        return {"embedding": F.normalize(x, dim=1), "logits": None}


class TemporalModel(nn.Module):
    def __init__(self, cfg, classes, clip_length, load_pretrained=True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        self.pretrained = cfg.get("pretrained", True)
        self.encoder_mode = cfg.get("encoder_mode", "frozen")
        if self.encoder_mode not in {"frozen", "last_block", "full"}:
            raise ValueError("encoder_mode must be frozen, last_block, or full")
        if not self.pretrained and self.encoder_mode != "full":
            raise ValueError("A randomly initialized encoder must be trained (encoder_mode=full)")
        encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if self.pretrained and load_pretrained else None)
        encoder.fc = nn.Identity()
        self.encoder = encoder
        if self.encoder_mode != "full":
            self.encoder.requires_grad_(False)
            if self.encoder_mode == "last_block":
                self.encoder.layer4.requires_grad_(True)
        dim = cfg.get("hidden_dim", 256)
        layers, heads = cfg.get("layers", 2), cfg.get("heads", 4)
        self.project = nn.Linear(512, dim)
        self.kind = cfg["name"].removeprefix("resnet_")
        if self.kind in {"gru", "lstm"}:
            cls = nn.GRU if self.kind == "gru" else nn.LSTM
            self.temporal = cls(dim, dim, num_layers=layers, batch_first=True,
                                dropout=cfg.get("dropout", 0.1) if layers > 1 else 0)
        elif self.kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                dim, heads, 4 * dim, cfg.get("dropout", 0.1), batch_first=True, norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        elif self.kind == "xlstm":
            from xlstm import (
                xLSTMBlockStack, xLSTMBlockStackConfig, mLSTMBlockConfig, mLSTMLayerConfig,
                sLSTMBlockConfig, sLSTMLayerConfig, FeedForwardConfig,
            )
            slstm_at = cfg.get("slstm_at", [])
            if any(i < 0 or i >= layers for i in slstm_at):
                raise ValueError("Invalid sLSTM block index")
            stack = xLSTMBlockStackConfig(
                mlstm_block=mLSTMBlockConfig(mlstm=mLSTMLayerConfig(num_heads=heads, conv1d_kernel_size=4)),
                slstm_block=sLSTMBlockConfig(
                    slstm=sLSTMLayerConfig(backend=cfg.get("slstm_backend", "vanilla"), num_heads=heads),
                    feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
                ) if slstm_at else None,
                embedding_dim=dim, context_length=clip_length, num_blocks=layers, slstm_at=slstm_at,
            )
            self.temporal = xLSTMBlockStack(stack)
        else:
            raise ValueError(self.kind)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, cfg.get("embedding_dim", 256)))
        self.classifier = nn.Linear(cfg.get("embedding_dim", 256), classes)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.provenance = {
            "name": cfg["name"], "encoder_weights": "ResNet18_Weights.IMAGENET1K_V1" if self.pretrained else None,
            "encoder_mode": self.encoder_mode, "xlstm_implementation": "NX-AI/xlstm==1.0.8" if self.kind == "xlstm" else None,
            "slstm_at": cfg.get("slstm_at", []) if self.kind == "xlstm" else None,
        }

    def train(self, mode=True):
        super().train(mode)
        if self.encoder_mode != "full":
            self.encoder.eval()  # freeze running BN statistics as well as parameters
            if self.encoder_mode == "last_block":
                self.encoder.layer4.train(mode)
        return self

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w).expand(-1, 3, -1, -1)
        if self.pretrained:
            x = (x - self.mean) / self.std
        with torch.set_grad_enabled(self.training and self.encoder_mode != "frozen" and torch.is_grad_enabled()):
            features = self.encoder(x)
        x = self.project(features.reshape(b, t, -1))
        if self.kind == "transformer":
            dim = x.shape[-1]
            position = torch.arange(t, device=x.device, dtype=x.dtype).unsqueeze(1)
            frequency = torch.exp(torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / dim))
            encoding = torch.zeros(t, dim, device=x.device, dtype=x.dtype)
            encoding[:, 0::2] = torch.sin(position * frequency)
            encoding[:, 1::2] = torch.cos(position * frequency[:encoding[:, 1::2].shape[1]])
            x = x + encoding
        x = self.temporal(x)
        if isinstance(x, tuple):
            x = x[0]
        embedding = F.normalize(self.head(x.mean(1)), dim=1)
        return {"embedding": embedding, "logits": self.classifier(embedding)}
