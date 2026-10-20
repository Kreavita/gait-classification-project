from __future__ import annotations

import numpy as np

from .metrics import bootstrap_retrieval, retrieval


def protocol_pairs(rows, protocol):
    """Return all specified comparisons; exclusion applies to the whole recording."""
    comparisons = protocol.get("comparisons", [
        {"name": f"normal_to_{condition}", "gallery_condition": "normal", "probe_condition": condition}
        for condition in ["normal", "bag", "fast"]
    ])
    result = []
    for spec in comparisons:
        gallery = [i for i, r in enumerate(rows)
                   if r["condition"] == spec["gallery_condition"]
                   and (not spec.get("gallery_environment") or r["environment"] == spec["gallery_environment"])]
        queries = [i for i, r in enumerate(rows)
                   if r["condition"] == spec["probe_condition"]
                   and (not spec.get("probe_environment") or r["environment"] == spec["probe_environment"])]
        allowed = np.zeros((len(queries), len(gallery)), dtype=bool)
        for i, q in enumerate(queries):
            for j, g in enumerate(gallery):
                allowed[i, j] = (
                    rows[q]["source_recording_id"] != rows[g]["source_recording_id"]
                    and (not rows[q].get("content_fingerprint")
                         or rows[q]["content_fingerprint"] != rows[g].get("content_fingerprint"))
                )
        result.append((spec["name"], gallery, queries, allowed))
    return result


def evaluate_embeddings(embeddings, rows, protocol, bootstrap=0, seed=42):
    if len({r["split"] for r in rows}) != 1 or rows[0]["split"] not in {"val", "test"}:
        raise ValueError("Evaluation requires exactly one held-out identity split")
    if len(embeddings) != len(rows):
        raise ValueError("Embedding count must equal recording count")
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if not np.isfinite(embeddings).all() or (np.linalg.norm(embeddings, axis=1) < 1e-12).any():
        raise ValueError("Non-finite or zero embeddings")
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    tasks = {}
    for name, gallery, queries, allowed in protocol_pairs(rows, protocol):
        if not gallery or not queries:
            tasks[name] = {"status": "unavailable", "reason": "Missing gallery or probe condition/environment"}
            continue
        similarity = embeddings[queries] @ embeddings[gallery].T
        value = retrieval(similarity, [rows[q]["person_id"] for q in queries],
                          [rows[g]["person_id"] for g in gallery], allowed)
        value["gallery_recordings"] = len(gallery)
        if value["status"] == "ok" and bootstrap:
            value["confidence_interval"] = bootstrap_retrieval(value["per_query"], seed, bootstrap)
        tasks[name] = value
    valid = [v["mAP"] for v in tasks.values() if v["status"] == "ok"]
    return {"split": rows[0]["split"], "distance": "cosine", "aggregation": "macro identity",
            "selection_mAP": float(np.mean(valid)) if valid else None, "comparisons": tasks}
