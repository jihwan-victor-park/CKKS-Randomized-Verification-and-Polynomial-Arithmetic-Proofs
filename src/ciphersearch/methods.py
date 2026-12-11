"""Registry tying each search method's server half to its client half."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .diagonal_search import DiagonalIndex, diagonal_steps, extract_diagonal_scores
from .naive_search import NaiveIndex, extract_naive_scores
from .packed_search import PackedIndex, extract_packed_scores
from .packing import next_power_of_two, reduction_shifts


@dataclass(frozen=True)
class Method:
    index: type                  # server: Index(ev, documents)
    extract: Callable            # client: (decrypted, num_docs, dimension, slots) -> scores
    rotation_steps: Callable     # client: (dimension, slots) -> Galois key steps to generate


def _block_steps(dimension: int, slots: int) -> list[int]:
    return reduction_shifts(next_power_of_two(dimension))


METHODS = {
    "naive": Method(NaiveIndex, extract_naive_scores, _block_steps),
    "packed": Method(PackedIndex, extract_packed_scores, _block_steps),
    "diagonal": Method(DiagonalIndex, extract_diagonal_scores, diagonal_steps),
}
