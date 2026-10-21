from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

from thermal_gait.models import build_model
from thermal_gait.training.losses import model_loss


@pytest.mark.parametrize("name,extra", [
    ("resnet_gru", {}), ("resnet_lstm", {}), ("resnet_transformer", {}),
    pytest.param("resnet_xlstm", {}, id="resnet_xlstm"),
    pytest.param("resnet_xlstm", {"layers": 2, "slstm_at": [1], "slstm_backend": "vanilla"},
                 id="resnet_xlstm_mixed"),
])
def test_temporal_forward_backward_and_deterministic_inference(name, extra):
    if name == "resnet_xlstm" and find_spec("xlstm") is None:
        pytest.skip("Install the xlstm extra")
    torch.manual_seed(1)
    model = build_model({"name": name, "pretrained": False, "encoder_mode": "full",
                         "hidden_dim": 32, "embedding_dim": 16, "layers": 1, **extra}, 2, 4)
    x = torch.rand(4, 4, 1, 32, 32)
    loss, _ = model_loss(model(x), torch.tensor([0, 0, 1, 1]), {})
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None for p in model.temporal.parameters())
    model.eval()
    with torch.no_grad():
        a, b = model(x)["embedding"], model(x)["embedding"]
    assert torch.equal(a, b)
    assert a.shape == (4, 16)


def test_frozen_encoder_does_not_update_batchnorm():
    model = build_model({"name": "resnet_gru", "pretrained": True, "encoder_mode": "frozen",
                         "hidden_dim": 16, "layers": 1}, 2, 4, load_pretrained=False)
    model.train()
    assert not model.encoder.training
    before = model.encoder.bn1.running_mean.clone()
    model(torch.rand(2, 4, 1, 32, 32))["logits"].sum().backward()
    assert torch.equal(before, model.encoder.bn1.running_mean)
    assert all(p.grad is None for p in model.encoder.parameters())


@pytest.mark.integration
@pytest.mark.parametrize("name", ["gaitbase", "deepgaitv2", "gaitpart", "gaitgl"])
def test_official_opengait_networks(name):
    if not Path("external/OpenGait/.git").exists():
        pytest.skip("Run scripts/setup_opengait.py to test the official checkout")
    model = build_model({"name": name}, 2, 4)
    x = torch.rand(4, 4, 1, 64, 44)
    loss, _ = model_loss(model(x), torch.tensor([0, 0, 1, 1]), {"logit_scale": 16})
    loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    with torch.no_grad():
        assert model(x)["embedding"].shape[0] == 4


@pytest.mark.parametrize("name", ["videomae", "dinov2", "vivit"])
def test_huggingface_adapters_with_tiny_local_synthetic_checkpoints(tmp_path, name):
    tr = pytest.importorskip("transformers")
    common = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, image_size=32)
    if name == "videomae":
        cfg = tr.VideoMAEConfig(**common, num_frames=4, patch_size=16, tubelet_size=2, num_labels=3)
        encoder = tr.VideoMAEForVideoClassification(cfg)
        processor = tr.VideoMAEImageProcessor()
    elif name == "vivit":
        cfg = tr.VivitConfig(**common, num_frames=4, tubelet_size=[2, 16, 16])
        encoder = tr.VivitModel(cfg)
        processor = tr.VivitImageProcessor()
    else:
        cfg = tr.Dinov2Config(**common, patch_size=16)
        encoder = tr.Dinov2Model(cfg)
        processor = tr.BitImageProcessor()
    encoder.save_pretrained(tmp_path)
    processor.save_pretrained(tmp_path)
    model = build_model({"name": name, "model_id": str(tmp_path), "encoder_mode": "frozen",
                         "embedding_dim": 16, "local_files_only": True}, 2, 4)
    x = torch.rand(4, 4, 1, 32, 32)
    model.train()
    loss, _ = model_loss(model(x), torch.tensor([0, 0, 1, 1]), {})
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.head[-1].weight.grad is not None
