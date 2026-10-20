from __future__ import annotations

import numpy as np


def verification(scores, positives, far_targets=(0.001, 0.01)):
    scores, positives = np.asarray(scores, dtype=float), np.asarray(positives, dtype=bool)
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if not n_pos or not n_neg:
        return {"status": "unavailable", "reason": "Both positive and negative pairs required",
                "positive_pairs": n_pos, "negative_pairs": n_neg}
    order = np.argsort(-scores, kind="stable")
    scores, positives = scores[order], positives[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    tp = np.r_[0, np.cumsum(positives)[ends]]
    fp = np.r_[0, np.cumsum(~positives)[ends]]
    tpr, fpr = tp / n_pos, fp / n_neg
    difference = fpr - (1 - tpr)
    i = int(np.searchsorted(difference, 0))
    if difference[i] == 0:
        eer = fpr[i]
    else:
        alpha = -difference[i - 1] / (difference[i] - difference[i - 1])
        eer = fpr[i - 1] + alpha * (fpr[i] - fpr[i - 1])
    return {
        "status": "ok", "roc_auc": float(np.trapz(tpr, fpr)), "eer": float(eer),
        "positive_pairs": n_pos, "negative_pairs": n_neg, "far_resolution": 1 / n_neg,
        "tar_at_far": {str(target): float(tpr[fpr <= target].max()) for target in far_targets},
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def retrieval(similarity, query_ids, gallery_ids, allowed):
    similarity, allowed = np.asarray(similarity), np.asarray(allowed, dtype=bool)
    per_query, skipped = [], 0
    query_ids, gallery_ids = np.asarray(query_ids), np.asarray(gallery_ids)
    pair_scores, pair_targets = [], []
    for i, identity in enumerate(query_ids):
        indices = np.flatnonzero(allowed[i])
        targets = gallery_ids[indices] == identity
        # All admissible pairs enter verification, including queries without a genuine.
        pair_scores.extend(similarity[i, indices].tolist())
        pair_targets.extend(targets.tolist())
        if not targets.any():
            skipped += 1
            continue
        order = np.argsort(-similarity[i, indices], kind="stable")
        relevant = targets[order]
        ranks = np.flatnonzero(relevant) + 1
        ap = np.mean(np.arange(1, len(ranks) + 1) / ranks)
        per_query.append({"person_id": str(identity), "rank1": float(relevant[0]),
                          "rank5": float(relevant[:5].any()), "mAP": float(ap)})
    if not per_query:
        return {"status": "unavailable", "reason": "No independent genuine gallery/probe pairs",
                "queries": len(query_ids), "skipped_queries": skipped, "per_query": []}
    # Macro-average identities to prevent identities with more recordings dominating.
    identities = sorted({q["person_id"] for q in per_query})
    metrics = {}
    per_identity = []
    for identity in identities:
        subset = [q for q in per_query if q["person_id"] == identity]
        per_identity.append({k: float(np.mean([q[k] for q in subset])) for k in ("rank1", "rank5", "mAP")})
    for key in ("rank1", "rank5", "mAP"):
        metrics[key] = float(np.mean([q[key] for q in per_identity]))
    return {
        "status": "ok", **metrics, "queries": len(query_ids), "valid_queries": len(per_query),
        "skipped_queries": skipped, "identities": len(identities), "per_query": per_query,
        "verification": verification(pair_scores, pair_targets),
    }


def bootstrap_retrieval(per_query, seed=42, repetitions=1000):
    identities = sorted({q["person_id"] for q in per_query})
    if len(identities) < 2 or repetitions <= 0:
        return None
    keys = ["rank1", "rank5", "mAP"]
    values = np.array([[np.mean([q[k] for q in per_query if q["person_id"] == p]) for k in keys] for p in identities])
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(identities), (repetitions, len(identities)))].mean(1)
    low, high = np.quantile(samples, [.025, .975], axis=0)
    return {"method": "query-identity bootstrap conditional on fixed gallery",
            "repetitions": repetitions, "seed": seed,
            "intervals": {k: [float(a), float(b)] for k, a, b in zip(keys, low, high)}}
