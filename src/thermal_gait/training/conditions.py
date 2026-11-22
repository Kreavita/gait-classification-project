"""Walking-condition classification; identities are split groups, never targets."""
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler

LABELS = {"normal": 0, "bag": 1, "fast": 2}
TARGETS = {'condition_classification': LABELS, 'bag_classification': {'normal': 0, 'bag': 1, 'fast': 0}}
CLASS_NAMES = {'condition_classification': LABELS, 'bag_classification': {'no_bag': 0, 'bag': 1}}


TARGETS['pace_classification'] = {'normal': 0, 'fast': 1}
CLASS_NAMES['pace_classification'] = TARGETS['pace_classification']


def is_classification(cfg):
    return cfg.get('task', 'reid') in TARGETS


class ConditionBatchSampler(Sampler):
    """Uniform class draws, then uniform recordings; deterministic per-draw clips."""
    def __init__(self, rows, batch_size, batches, seed, targets=None):
        targets = targets or LABELS
        self.groups = [[i for i, r in enumerate(rows) if targets[r['condition']] == c]
                       for c in sorted(set(targets.values()))]
        if not all(self.groups) or batch_size < 1 or batches < 1:
            raise ValueError('All target classes and positive batch size/steps are required')
        self.batch_size, self.batches, self.seed, self.epoch = batch_size, batches, seed, 0

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1000003)
        for _ in range(self.batches):
            yield [(rng.choice(rng.choice(self.groups)), rng.randrange(2**32))
                   for _ in range(self.batch_size)]


class ConditionHead(nn.Module):
    """Documented replacement head for architectures without classification logits."""
    def __init__(self, backbone, dimensions, classes):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(dimensions, classes)
        self.provenance = {**backbone.provenance, 'condition_head': {'input_dim': dimensions, 'classes': classes}}

    def forward(self, x):
        output = self.backbone(x)
        return {**output, 'logits': self.classifier(output['embedding'])}


def classification_loss(output, labels, cfg, classes=3):
    logits = output['logits']
    if logits is None or logits.ndim not in (2, 3) or logits.shape[1] != classes:
        raise ValueError('Classification logits have wrong class count')
    targets = labels[:, None].expand(-1, logits.shape[-1]) if logits.ndim == 3 else labels
    loss = F.cross_entropy(logits.float() * cfg.get('logit_scale', 1), targets,
                           label_smoothing=cfg.get('label_smoothing', 0), reduction='none').mean()
    return loss, {'cross_entropy': float(loss.detach())}


@torch.no_grad()
def predict_probabilities(model, dataset, cfg, device, bf16):
    model.eval()
    classes = len(CLASS_NAMES[cfg["task"]])
    collected = [[] for _ in dataset.rows]
    loader = DataLoader(dataset, batch_size=cfg['training'].get('eval_batch_size', 8),
                        num_workers=cfg['data'].get('workers', 0), pin_memory=device.type == 'cuda')
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch['frames'].to(device))['logits']
        if logits is None or logits.ndim not in (2, 3) or logits.shape[1] != classes:
            shape = None if logits is None else tuple(logits.shape)
            raise ValueError(f'Unexpected classification logits: got {shape}; expected [batch, {classes}] or [batch, {classes}, parts] in eval mode')
        probabilities = (logits.float() * cfg['training'].get('logit_scale', 1)).softmax(1)
        if probabilities.ndim == 3:
            probabilities = probabilities.mean(2)
        for index, probability in zip(batch['row_index'].tolist(), probabilities.cpu().numpy()):
            collected[index].append(probability)
    # Each recording contributes exactly once regardless of its duration/clip count.
    return np.stack([np.mean(values, axis=0) for values in collected])


def classification_metrics(probabilities, rows, task="condition_classification"):
    labels, targets = CLASS_NAMES[task], TARGETS[task]
    classes = len(labels)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(rows), classes) or not len(rows):
        raise ValueError('Expected one class probability vector per recording')
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probabilities')
    truth = np.array([targets[r['condition']] for r in rows])
    predicted = probabilities.argmax(1)

    def score(indices):
        matrix = np.zeros((classes, classes), dtype=int)
        np.add.at(matrix, (truth[indices], predicted[indices]), 1)
        support, selected = matrix.sum(1), matrix.sum(0)
        tp = np.diag(matrix)
        recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
        precision = np.divide(tp, selected, out=np.zeros(classes), where=selected > 0)
        f1 = np.divide(2 * tp, support + selected, out=np.zeros(classes), where=(support + selected) > 0)
        return {'recordings': int(matrix.sum()), 'accuracy': float(tp.sum() / matrix.sum()),
                'balanced_accuracy': float(recall[support > 0].mean()),
                'macro_f1': float(f1.mean()), 'confusion_matrix': matrix.tolist(),
                'per_class': {name: {'support': int(support[i]), 'precision': float(precision[i]),
                                     'recall': float(recall[i]) if support[i] else None, 'f1': float(f1[i])}
                              for name, i in labels.items()}}

    return {'task': task, 'labels': labels, 'condition_to_target': targets, 'unit': 'recording',
            'included_conditions': sorted({r['condition'] for r in rows}),
            'aggregation': 'mean clip probabilities; mean part probabilities where applicable',
            'confusion_matrix_axes': 'rows=true, columns=predicted; class order follows labels',
            'tie_policy': 'argmax chooses first class on exact ties',
            'overall': score(np.arange(len(rows))),
            'by_condition': {c: score(np.array([i for i, r in enumerate(rows) if r['condition'] == c]))
                             for c in sorted({r['condition'] for r in rows})},
            'by_environment': {env: score(np.array([i for i, r in enumerate(rows) if r['environment'] == env]))
                               for env in sorted({r['environment'] for r in rows})}}


def fit_centroids(embeddings, rows, task="condition_classification"):
    """Fixed-feature baseline: fit ONLY on training recordings, no label leakage."""
    targets = TARGETS[task]
    return np.stack([np.mean(embeddings[[targets[r['condition']] == c for r in rows]], axis=0)
                     for c in range(len(CLASS_NAMES[task]))])


def centroid_probabilities(embeddings, centroids):
    scores = -((embeddings[:, None] - centroids[None]) ** 2).sum(2)
    scores -= scores.max(1, keepdims=True)
    probabilities = np.exp(scores)
    return probabilities / probabilities.sum(1, keepdims=True)
