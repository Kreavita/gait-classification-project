from pathlib import Path

import pytest
import torch

from thermal_gait.models import build_model
from thermal_gait.models.transfer import load_transfer, convert_dino_keys, verified_weights
from thermal_gait.training.losses import model_loss
from thermal_gait.utils import load_config, file_hash


@pytest.mark.integration
@pytest.mark.parametrize("name,config", [
    ("foundationgait", "configs/experiments/E09_foundationgait.yaml"),
    ("biggergait", "configs/experiments/E08_biggergait.yaml"),
])
def test_official_transfer_gradients_freezing_and_checkpoint_completeness(name, config):
    if not Path("external/OpenGait/.git").exists():
        pytest.skip("Run scripts/setup_opengait.py")
    pytest.importorskip("transformers")
    cfg = load_config(config)
    # Random tensors validate mechanics only; never presented as pretrained results.
    model = build_model(cfg["model"], 3, 2, load_pretrained=False)
    model.train()
    x = torch.rand(4, 2, 1, 64, 44)
    loss, _ = model_loss(model(x), torch.tensor([0, 0, 1, 1]), cfg["training"])
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
    for module in model.frozen_modules:
        assert not module.training
        assert all(p.grad is None for p in module.parameters())
    model.eval()
    bn_state = {k: v.clone() for k, v in model.named_buffers() if 'running_' in k or 'num_batches_tracked' in k}
    with torch.no_grad():
        first, second = model(x)["embedding"], model(x)["embedding"]
        single = model(x[:1])
    assert torch.equal(first, second) and first.shape[0] == 4
    assert single['logits'].shape[:2] == (1, 3)
    assert torch.isfinite(single['logits']).all()
    assert all(torch.equal(dict(model.named_buffers())[k], value) for k, value in bn_state.items())
    if name == 'biggergait':
        assert all(not head.BNNecks._forward_hooks for head in model.network.Gait_Net.real_gait)
        # Request the upstream return dictionary with all child layers still in eval mode.
        model.training = model.network.training = True
        try:
            with torch.no_grad():
                reference = model(x[:1])['logits']
        finally:
            model.training = model.network.training = False
        assert reference.shape == (1, 3, 192)  # Six feature groups with 32 body parts each.
        torch.testing.assert_close(single['logits'], reference)
    state = model.network.state_dict()
    if name == "foundationgait":
        state = {k: v for k, v in state.items() if k.startswith("teacher_backbone.")}
        removed = next(k for k in state if k.endswith("weight"))
    else:
        removed = next(k for k in state if k.startswith("Mask_Branch.") and k.endswith("weight"))
    load_transfer(model.network, name, state)
    incomplete = {k: v for k, v in state.items() if k != removed}
    with pytest.raises((ValueError, RuntimeError)):
        load_transfer(model.network, name, incomplete)


def test_original_dino_qkv_conversion_preserves_attention():
    # Verify the actual projection computation, not just parameter names.
    torch.manual_seed(4)
    x = torch.randn(2, 5, 12)
    weight, bias = torch.randn(36, 12), torch.randn(36)
    converted = convert_dino_keys({"blocks.0.attn.qkv.weight": weight, "blocks.0.attn.qkv.bias": bias})
    qkv = torch.nn.functional.linear(x, weight, bias).chunk(3, -1)
    actual = [torch.nn.functional.linear(
        x, converted[f"encoder.layer.0.attention.attention.{part}.weight"],
        converted[f"encoder.layer.0.attention.attention.{part}.bias"],
    ) for part in ["query", "key", "value"]]
    for expected, result in zip(qkv, actual):
        torch.testing.assert_close(expected, result)
    with pytest.raises(ValueError, match="Unsupported"):
        convert_dino_keys({"unknown.weight": weight})


def test_transfer_checks_hash_before_deserializing(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": {"weight": torch.ones(2)}}, path)
    spec = {"path": str(path), "sha256": file_hash(path)}
    assert torch.equal(verified_weights(spec)["weight"], torch.ones(2))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verified_weights(spec)
