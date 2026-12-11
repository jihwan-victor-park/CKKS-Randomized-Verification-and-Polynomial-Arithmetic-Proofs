"""Diagonal packing (extension): Halevi-Shoup matrix-vector product with baby/giant steps.

Why it is fundamentally cheaper than block packing: block packing rotates every RESULT,
so rotations grow with the number of batches. Here the rotations are mostly applied to
the QUERY, which is the same for every batch, so they are paid once and shared.

    score_j = sum_k documents[j, (j+k) mod p] * q[(j+k) mod p]
            = sum_k diag_k[j] * rot_k(q)[j]

With k = g*n1 + h (h: baby step, g: giant step) and rot_{g*n1} pulled out of the sum:

    scores = sum_g rot_{g*n1}( sum_h rot_{-g*n1}(diag_{g*n1+h}) * rot_h(q) )

The outer sum is evaluated Horner-style, so only TWO Galois keys are needed: steps 1, n1.
One result ciphertext carries up to S document scores, one per slot, with no garbage.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .ckks_backend import Evaluation
from .packing import bsgs_split, next_power_of_two, pack_diagonal


class DiagonalIndex:
    method = "diagonal"

    def __init__(self, ev: Evaluation, documents: np.ndarray) -> None:
        self.ev, self.documents = ev, np.asarray(documents, dtype=np.float64)
        self.padded_dimension = next_power_of_two(self.documents.shape[1])
        if self.padded_dimension > ev.slots:
            raise ValueError("padded dimension exceeds the available slots")
        self.n1, self.n2 = bsgs_split(self.padded_dimension)
        self.num_batches = -(-len(self.documents) // ev.slots)  # groups of S documents
        self._cache: dict[tuple[int, int], object] = {}

    def diagonal_plaintext(self, group: int, k: int):
        docs = self.documents[group * self.ev.slots : (group + 1) * self.ev.slots]
        diagonal = pack_diagonal(docs, k, self.ev.slots)
        if not diagonal.any():
            return None  # all padding: contributes nothing, and SEAL rejects x * 0
        giant = (k // self.n1) * self.n1
        return self.ev.encode(np.roll(diagonal, giant))  # roll right = rot_{-giant}

    def precompute(self) -> None:
        for g in range(self.num_batches):
            for k in range(self.padded_dimension):
                self._cache[g, k] = self.diagonal_plaintext(g, k)

    def evaluate(self, query_ct) -> Iterator:
        ev = self.ev
        baby = [query_ct]  # rot_0(q) ... rot_{n1-1}(q), shared by every group
        for _ in range(self.n1 - 1):
            baby.append(ev.rotate(baby[-1], 1))

        for group in range(self.num_batches):
            acc = None
            for g in reversed(range(self.n2)):  # Horner: acc = rot_{n1}(acc) + inner_g
                inner = None
                for h in range(self.n1):
                    key = (group, g * self.n1 + h)
                    pt = self._cache[key] if key in self._cache else self.diagonal_plaintext(*key)
                    if pt is None:
                        continue
                    term = ev.multiply_plain(baby[h], pt)
                    if inner is None:
                        inner = term
                    else:
                        ev.add_inplace(inner, term)
                if inner is not None:
                    ev.rescale(inner)  # one rescale per giant step, not per product
                if acc is not None:
                    acc = ev.rotate(acc, self.n1)
                    if inner is not None:
                        ev.add_inplace(acc, inner)
                else:
                    acc = inner
            ev.shrink(acc)
            yield acc


def diagonal_steps(dimension: int, slots: int) -> list[int]:
    n1, n2 = bsgs_split(next_power_of_two(dimension))
    return ([1] if n1 > 1 else []) + ([n1] if n2 > 1 else [])


def extract_diagonal_scores(decrypted, num_docs: int, dimension: int, slots: int) -> np.ndarray:
    scores = np.concatenate(list(decrypted))
    if len(scores) < num_docs:
        raise ValueError("results do not cover every document")
    return scores[:num_docs]
