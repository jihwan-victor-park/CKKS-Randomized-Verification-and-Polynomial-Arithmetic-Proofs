"""Numerical-error metrics (CKKS vs NumPy) and retrieval metrics (vs human labels).

Keep the two families apart: TopKAgreement says "encryption did not change the ranking";
Recall/nDCG say "the ranking is good". A short embedding can have perfect agreement and
poor recall.
"""

from __future__ import annotations

import numpy as np


def error_metrics(reference: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    diff = np.asarray(measured, float) - np.asarray(reference, float)
    return {"mae": float(np.mean(np.abs(diff))), "rmse": float(np.sqrt(np.mean(diff**2))),
            "max_error": float(np.max(np.abs(diff)))}


def topk_agreement(a, b, k: int) -> float:
    """|top-k(a) ∩ top-k(b)| / k, for two ranked lists of ids."""
    return len(set(list(a)[:k]) & set(list(b)[:k])) / k


def recall_at_k(ranked_ids, relevant: set, k: int) -> float:
    if not relevant:
        raise ValueError("query has no relevant documents")
    return len(set(list(ranked_ids)[:k]) & set(relevant)) / len(relevant)


def ndcg_at_k(ranked_ids, relevance: dict, k: int) -> float:
    """nDCG with linear gain and log2(rank + 1) discount, as in trec_eval and BEIR."""
    gains = [relevance.get(doc, 0) for doc in list(ranked_ids)[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    discount = lambda g: sum(x / np.log2(i + 2) for i, x in enumerate(g))
    best = discount(ideal)
    if best == 0:
        raise ValueError("query has no relevant documents")
    return float(discount(gains) / best)


def mrr_at_k(ranked_ids, relevant: set, k: int) -> float:
    for rank, doc in enumerate(list(ranked_ids)[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0
