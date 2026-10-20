"""Compose pinned official networks with this project's single-GPU research runner.

Only the BaseModel training infrastructure is replaced. Network source files and
backbones are loaded unmodified from a verified checkout, under a private namespace.
This is an adapted training protocol, not a reproduction of the upstream benchmark.
"""
from __future__ import annotations

import copy
import ast
import importlib.util
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from thermal_gait.utils import BlockedExperiment, file_hash, git_info

COMMIT = "4d228e154ae6f7473db49e0ef33493be0c137601"
MODELS = {
    "gaitbase": ("baseline", "Baseline", "gaitbase/gaitbase_da_casiab.yaml"),
    "deepgaitv2": ("deepgaitv2", "DeepGaitV2", "deepgaitv2/DeepGaitV2_casiab.yaml"),
    "gaitpart": ("gaitpart", "GaitPart", "gaitpart/gaitpart.yaml"),
    "gaitgl": ("gaitgl", "GaitGL", "gaitgl/gaitgl.yaml"),
    "foundationgait": ("foundationgait", "FoundationGait_Scaling_Finetune", "foundationgait/finetune_ccpg_0.03B.yaml"),
    "biggergait": ("BiggerGait_DINOv2", "BiggerGait__DINOv2", "biggergait/biggergait__DINOv2_Group_CCPG.yaml"),
}


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_definitions(name, path, names, namespace):
    """Load exact upstream class definitions, excluding unrelated DDP/pretraining imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Official definitions changed: {path}")
    module = types.ModuleType(name)
    module.__dict__.update(namespace)
    sys.modules[name] = module
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


def official_class(root, name):
    prefix = "_thermal_gait_opengait"
    for suffix in ["", ".modeling", ".modeling.models", ".modeling.backbones"]:
        key = prefix + suffix
        if key not in sys.modules:
            package = types.ModuleType(key)
            package.__path__ = []
            sys.modules[key] = package
    # Upstream uses an absolute `utils` import. Restrict that alias to module loading.
    previous_utils = sys.modules.get("utils")
    try:
        common = load_file(prefix + ".utils", root / "opengait/utils/common.py")
        sys.modules["utils"] = common
        modules = load_file(prefix + ".modeling.modules", root / "opengait/modeling/modules.py")
        resnet = load_file(prefix + ".modeling.backbones.resnet", root / "opengait/modeling/backbones/resnet.py")
        plain = load_file(prefix + ".modeling.backbones.plain", root / "opengait/modeling/backbones/plain.py")

        class NetworkOnlyBase(nn.Module):
            def get_backbone(self, cfg):
                args = dict(cfg)
                typ = args.pop("type")
                return {"ResNet9": resnet.ResNet9, "Plain": plain.Plain}[typ](**args)

        base = types.ModuleType(prefix + ".modeling.base_model")
        base.BaseModel = NetworkOnlyBase
        sys.modules[base.__name__] = base
        filename, classname, _ = MODELS[name]
        module_name = prefix + ".modeling.models." + filename
        source_path = root / f"opengait/modeling/models/{filename}.py"
        if name in {"foundationgait", "biggergait"}:
            from einops import rearrange
            from functools import partial
            import torch.utils.checkpoint as cp
            namespace = {key: value for key, value in vars(modules).items() if not key.startswith("_")}
            namespace.update(torch=torch, nn=nn, F=F, BaseModel=NetworkOnlyBase,
                             rearrange=rearrange, cp=cp, partial=partial)
            if name == "foundationgait":
                namespace["blocks_map"] = {"2d": modules.BasicBlock2D, "p3d": modules.BasicBlockP3D,
                                           "3d": modules.BasicBlock3D}
                definitions = ["DeepGaitV2_SSL", classname]
            else:
                helper_name = prefix + ".modeling.models.BigGait_utils"
                package = types.ModuleType(helper_name)
                package.__path__ = []
                sys.modules[helper_name] = package
                helper = load_file(helper_name + ".BigGait_GaitBase",
                                   root / "opengait/modeling/models/BigGait_utils/BigGait_GaitBase.py")
                namespace["Baseline_Share"] = helper.Baseline_Share
                definitions = ["infoDistillation", "ResizeToHW", classname]
            module = load_definitions(module_name, source_path, definitions, namespace)
        else:
            module = load_file(module_name, source_path)
        return getattr(module, classname)
    finally:
        if previous_utils is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils


def initialize_network(network):
    for layer in network.modules():
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and layer.affine:
            nn.init.normal_(layer.weight, 1.0, 0.02)
            nn.init.zeros_(layer.bias)


class OpenGaitModel(nn.Module):
    def __init__(self, cfg, classes, load_pretrained=True):
        super().__init__()
        root = Path(cfg.get("repo", "external/OpenGait")).resolve()
        info = git_info(root, tracked_only=True)
        if info["commit"] != COMMIT or info["dirty"]:
            raise BlockedExperiment(f"Need clean official OpenGait checkout at {COMMIT}; run scripts/setup_opengait.py")
        _, _, config_path = MODELS[cfg["name"]]
        official = yaml.safe_load((root / "configs" / config_path).read_text())
        model_cfg = copy.deepcopy(official["model_cfg"])
        if "SeparateBNNecks" in model_cfg:
            model_cfg["SeparateBNNecks"]["class_num"] = classes
        if "class_num" in model_cfg:
            model_cfg["class_num"] = classes
        cls = official_class(root, cfg["name"])
        network = cls.__new__(cls)
        nn.Module.__init__(network)
        network.cfgs = official  # GaitGL chooses its small architecture by source config dataset
        network.build_network(model_cfg)
        initialize_network(network)
        self.network, self.kind = network, cfg["name"]
        self.provenance = {"name": self.kind, "opengait_commit": COMMIT,
                           "source_config": config_path, "model_cfg": model_cfg,
                           "protocol": "thermal_gait single-GPU adaptation",
                           "checkpoint": None}
        if cfg.get("checkpoint") and load_pretrained:
            path = Path(cfg["checkpoint"])
            if not cfg.get("checkpoint_sha256") or file_hash(path) != cfg["checkpoint_sha256"]:
                raise BlockedExperiment("OpenGait checkpoint requires matching checkpoint_sha256")
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("model", state)
            current = network.state_dict()
            # Transfer excludes only identity classifier weights, never arbitrary shape mismatches.
            classifier_keys = {"BNNecks.fc_bin", "Head1.fc_bin"}
            filtered = {}
            for key, value in state.items():
                key = key.removeprefix("module.")
                if key in classifier_keys:
                    continue
                if key not in current or value.shape != current[key].shape:
                    raise ValueError(f"Unexpected checkpoint parameter: {key}")
                filtered[key] = value
            missing, extra = network.load_state_dict(filtered, strict=False)
            if set(missing) - classifier_keys or extra:
                raise ValueError(f"Incomplete OpenGait transfer: missing={missing}, extra={extra}")
            self.provenance["checkpoint"] = {"path": str(path), "sha256": file_hash(path)}

    def _forward(self, x):
        labels = torch.zeros(len(x), dtype=torch.long, device=x.device)
        result = self.network(([x[:, :, 0]], labels, None, None, None))
        parts = result["inference_feat"]["embeddings"]
        # Equal part weighting under cosine distance.
        embedding = F.normalize(F.normalize(parts.float(), dim=1).flatten(1), dim=1)
        features = result["training_feat"]
        return {
            "embedding": embedding,
            "metric_embedding": features["triplet"]["embeddings"],
            "logits": features.get("softmax", {}).get("logits"),
        }

    def forward(self, x):
        if self.kind == "gaitgl" and not self.training and len(x) > 1:
            parts = [self._forward(part) for part in x.split(1)]
            return {key: torch.cat([p[key] for p in parts]) if parts[0][key] is not None else None for key in parts[0]}
        return self._forward(x)
