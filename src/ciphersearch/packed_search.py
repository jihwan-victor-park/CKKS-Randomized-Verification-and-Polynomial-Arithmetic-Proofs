"""Packed (SIMD) encrypted search: B documents per ciphertext operation.

`BatchIndex` is shared with the naive baseline. The ONLY difference between the two is
`docs_per_batch` (B versus 1), so any measured speedup comes from packing alone.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .ckks_backend import Evaluation
from .packing import (calculate_batch_capacity, extract_block_scores, next_power_of_two,
                      pack_document_batch, reduction_shifts)


def encrypted_batch_dot_product(ev: Evaluation, query_ct, batch_pt, padded_dimension: int):
    """Enc(packed query) x packed documents -> Enc(scores at block-start slots).

    One multiplication, then log2(p) rotate-and-add rounds. After round t, slot j holds
    the sum of the 2^t products starting at j, so after log2(p) rounds slot b*p holds
    the full dot product of document b.
    """
    acc = ev.multiply_plain(query_ct, batch_pt)
    ev.rescale(acc)  # rescale first: rotating a smaller ciphertext is cheaper
    for shift in reduction_shifts(padded_dimension):
        ev.add_inplace(acc, ev.rotate(acc, shift))
    ev.shrink(acc)
    return acc


class BatchIndex:
    """Server-side index over normalized PUBLIC document vectors."""

    def __init__(self, ev: Evaluation, documents: np.ndarray, docs_per_batch: int) -> None:
        self.ev, self.documents = ev, np.asarray(documents, dtype=np.float64)
        self.docs_per_batch = docs_per_batch
        self.padded_dimension = next_power_of_two(self.documents.shape[1])
        self.num_batches = -(-len(self.documents) // docs_per_batch)
        self._cache: dict[int, object] = {}

    def batch_plaintext(self, t: int):
        start = t * self.docs_per_batch
        return self.ev.encode(pack_document_batch(
            self.documents[start : start + self.docs_per_batch], self.ev.slots))

    def precompute(self, batches: range | None = None) -> None:
        """Encode batches offline. Passing a range replaces the cache, to bound memory."""
        if batches is not None:
            self._cache.clear()
        for t in batches if batches is not None else range(self.num_batches):
            self._cache[t] = self.batch_plaintext(t)

    def evaluate(self, query_ct, batches: range | None = None) -> Iterator:
        """Yield one encrypted result per batch (a generator, to keep memory flat)."""
        for t in batches if batches is not None else range(self.num_batches):
            pt = self._cache[t] if t in self._cache else self.batch_plaintext(t)
            yield encrypted_batch_dot_product(self.ev, query_ct, pt, self.padded_dimension)


class PackedIndex(BatchIndex):
    method = "packed"

    def __init__(self, ev: Evaluation, documents: np.ndarray) -> None:
        super().__init__(ev, documents, calculate_batch_capacity(ev.slots, documents.shape[1]))


# --- client side -----------------------------------------------------------------------


def extract_scores(decrypted: Iterator[np.ndarray], num_docs: int, dimension: int,
                   docs_per_batch: int) -> np.ndarray:
    """Collect scores from decrypted results, never reading past the last real document."""
    p, scores, remaining = next_power_of_two(dimension), [], num_docs
    for slot_values in decrypted:
        count = min(docs_per_batch, remaining)
        scores.append(extract_block_scores(slot_values, p, count))
        remaining -= count
    if remaining:
        raise ValueError(f"results cover {num_docs - remaining} of {num_docs} documents")
    return np.concatenate(scores)


def extract_packed_scores(decrypted, num_docs: int, dimension: int, slots: int) -> np.ndarray:
    return extract_scores(decrypted, num_docs, dimension, calculate_batch_capacity(slots, dimension))
