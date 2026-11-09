from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from thermal_gait.data.prepare import representation_starts


class ClipDataset(Dataset):
    """Training windows or deterministic evaluation clips; tensors are T,C,H,W."""
    def __init__(self, rows, cache_root, representation, clip_length, stride=1,
                 training=False, eval_clips=4, labels=None, seed=42, label_field="person_id"):
        self.rows, self.root, self.representation = rows, Path(cache_root), representation
        self.length, self.stride, self.training, self.seed = clip_length, stride, training, seed
        self.labels, self.eval_clips = labels or {}, eval_clips
        self.label_field = label_field
        self.epoch = 0
        self.starts = [representation_starts(row, representation, clip_length, stride) for row in rows]
        missing = [r["sequence_id"] for r, starts in zip(rows, self.starts) if len(starts) == 0]
        if missing:
            raise ValueError(f"{len(missing)} recordings have no valid {clip_length}-frame clip: {missing[:3]}")
        self.items = [(i, j) for i in range(len(rows))
                      for j in range(1 if training else min(eval_clips, len(self.starts[i])))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item):
        # Sampler supplies a per-draw seed, making resume independent of worker RNG.
        if isinstance(item, tuple):
            item, draw_seed = item
        else:
            draw_seed = self.seed + item + self.epoch * 1000003
        row_index, clip = self.items[item]
        starts = self.starts[row_index]
        if self.training:
            start = random.Random(draw_seed).choice(starts)
        else:
            picks = np.linspace(0, len(starts) - 1, min(self.eval_clips, len(starts))).astype(int)
            start = starts[picks[clip]]
        indices = start + np.arange(self.length) * self.stride
        row = self.rows[row_index]
        with np.load(self.root / row["cache_path"], allow_pickle=False) as data:
            array = data[self.representation][indices].copy()
        tensor = torch.from_numpy(array).float().unsqueeze(1) / 255.0
        return {"frames": tensor, "label": self.labels.get(row[self.label_field], -1), "row_index": row_index}


class IdentityBatchSampler(Sampler):
    """P identities × K independent recordings (replacement only when necessary)."""
    def __init__(self, rows, identities, recordings, batches, seed=42):
        self.groups = defaultdict(list)
        for i, row in enumerate(rows):
            self.groups[row["person_id"]].append(i)
        self.p, self.k, self.batches, self.seed, self.epoch = identities, recordings, batches, seed, 0
        if self.p < 2 or self.k < 2 or len(self.groups) < self.p:
            raise ValueError(f"P>=2, K>=2 and at least P identities required; found {len(self.groups)}, P={self.p}")

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1000003)
        for _ in range(self.batches):
            batch = []
            for person in rng.sample(sorted(self.groups), self.p):
                group = self.groups[person]
                selected = rng.sample(group, self.k) if len(group) >= self.k else rng.choices(group, k=self.k)
                batch.extend((i, rng.randrange(2**32)) for i in selected)
            yield batch
