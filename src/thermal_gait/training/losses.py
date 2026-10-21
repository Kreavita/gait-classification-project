import torch
from torch.nn import functional as F


def batch_hard_triplet(embeddings, labels, margin=0.2):
    if embeddings.ndim == 3:
        return torch.stack([batch_hard_triplet(part, labels, margin) for part in embeddings.unbind(2)]).mean()
    embeddings = F.normalize(embeddings.float(), dim=1)
    distance = torch.cdist(embeddings, embeddings)
    same = labels[:, None].eq(labels[None, :])
    positive = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    negative = ~same
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        raise ValueError("Metric loss requires positive and negative pairs; use P>=2,K>=2")
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(1).values
    hardest_negative = distance.masked_fill(~negative, torch.inf).min(1).values
    return F.relu(hardest_positive[valid] - hardest_negative[valid] + margin).mean()


def model_loss(output, labels, cfg):
    embedding = output.get("metric_embedding", output["embedding"])
    triplet = batch_hard_triplet(embedding, labels, cfg.get("margin", .2))
    logits = output["logits"]
    ce = triplet.new_zeros(())
    if logits is not None:
        target = labels[:, None].expand(-1, logits.shape[-1]) if logits.ndim == 3 else labels
        # Part logits [batch, classes, parts] dispatch to CUDA NLLLoss2d.
        # Its fused mean uses atomicAdd and rejects strict determinism in
        # torch 2.6. Reduce the unweighted per-item losses separately instead.
        ce = F.cross_entropy(logits.float() * cfg.get("logit_scale", 1.0), target,
                             label_smoothing=cfg.get("label_smoothing", 0.0), reduction="none").mean()
    total = cfg.get("triplet_weight", 1.0) * triplet + cfg.get("ce_weight", 1.0) * ce
    return total, {"triplet": float(triplet.detach()), "cross_entropy": float(ce.detach())}
