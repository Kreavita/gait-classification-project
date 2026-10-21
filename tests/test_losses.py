import pytest
import torch
from torch.nn import functional as F

from thermal_gait.training.losses import model_loss


@pytest.fixture
def strict_determinism():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@pytest.mark.parametrize("parts,smoothing,scale,dtype", [
    pytest.param(None, 0.1, 1.0, torch.float32, id="global"),
    pytest.param(1, 0.0, 16.0, torch.float32, id="single-part"),
    pytest.param(7, 0.1, 16.0, torch.float32, id="multiple-parts"),
    pytest.param(16, 0.1, 16.0, torch.bfloat16, id="multiple-parts-bf16"),
])
def test_model_loss_matches_partwise_reference_and_gradients(device, parts, smoothing, scale, dtype,
                                                            strict_determinism):
    # Use distinct class/part counts and noncontiguous logits, as in OpenGait.
    generator = torch.Generator().manual_seed(11)
    shape = (6, 3) if parts is None else (6, parts, 3)
    values = torch.randn(shape, generator=generator)
    if parts is not None:
        values = values.transpose(1, 2)
    logits = values.to(device=device, dtype=dtype).requires_grad_()
    reference_logits = logits.detach().clone().requires_grad_()
    labels = torch.tensor([2, 0, 1, 2, 0, 1], device=device)
    embedding = torch.randn(6, 8, generator=generator).to(device)
    cfg = {"triplet_weight": 0.0, "ce_weight": 1.7, "label_smoothing": smoothing, "logit_scale": scale}

    # Independent reference: a mean of standard 2D classification losses,
    # one per body part. This also runs with strict CUDA determinism.
    scores = reference_logits.float() * scale
    part_scores = [scores] if parts is None else scores.unbind(2)
    reference_ce = torch.stack([
        F.cross_entropy(part, labels, label_smoothing=smoothing) for part in part_scores
    ]).mean()
    expected = cfg["ce_weight"] * reference_ce
    expected_gradient, = torch.autograd.grad(expected, reference_logits)

    def evaluate():
        total, metrics = model_loss({"embedding": embedding, "logits": logits}, labels, cfg)
        gradient, = torch.autograd.grad(total, logits)
        return total.detach(), metrics, gradient

    actual, metrics, gradient = evaluate()
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-5, atol=1e-6)
    tolerance = {"rtol": 0.01, "atol": 0.002} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(gradient, expected_gradient, **tolerance)
    assert metrics["cross_entropy"] == pytest.approx(float(reference_ce.detach()), rel=1e-5)
    assert torch.isfinite(gradient).all()

    repeated, _, repeated_gradient = evaluate()
    assert torch.equal(actual, repeated)
    assert torch.equal(gradient, repeated_gradient)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
