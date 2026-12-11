"""Naive encrypted search: one encrypted dot product per document (the baseline).

It runs the same code as packed search with one document per batch: same backend,
parameters, rotation domain, and encrypted query. Nothing is slowed down artificially.
"""

from __future__ import annotations

import numpy as np

from .ckks_backend import Evaluation
from .packed_search import BatchIndex, extract_scores


class NaiveIndex(BatchIndex):
    method = "naive"

    def __init__(self, ev: Evaluation, documents: np.ndarray) -> None:
        super().__init__(ev, documents, docs_per_batch=1)


def extract_naive_scores(decrypted, num_docs: int, dimension: int, slots: int) -> np.ndarray:
    return extract_scores(decrypted, num_docs, dimension, docs_per_batch=1)
