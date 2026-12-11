"""Plaintext vector search: the correctness reference for every encrypted method."""

from __future__ import annotations

import numpy as np


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    """L2-normalize a vector or each row of a matrix. Zero-norm input is an error.

    Normalizing BEFORE encryption turns cosine similarity into a plain dot product,
    so the server never needs an encrypted square root or division.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"expected a vector or matrix, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("embedding contains NaN or infinity")
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot normalize a zero-norm embedding")
    return x / norms


def compute_plaintext_scores(query: np.ndarray, documents: np.ndarray) -> np.ndarray:
    """Dot product of `query` (d,) with every row of `documents` (M, d)."""
    query, documents = np.asarray(query), np.asarray(documents)
    if query.ndim != 1 or documents.ndim != 2:
        raise ValueError("query must be 1-D and documents 2-D")
    if query.shape[0] != documents.shape[1]:
        raise ValueError(f"dimension mismatch: query {query.shape[0]}, documents {documents.shape[1]}")
    return documents @ query


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and scores of the k best documents; ties go to the lower index."""
    scores = np.asarray(scores)
    if k < 1:
        raise ValueError("k must be positive")
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return order, scores[order]


def plaintext_search(query: np.ndarray, documents: np.ndarray, k: int = 10):
    """Normalize, score, rank."""
    return top_k(compute_plaintext_scores(normalize_embeddings(query),
                                          normalize_embeddings(documents)), k)
