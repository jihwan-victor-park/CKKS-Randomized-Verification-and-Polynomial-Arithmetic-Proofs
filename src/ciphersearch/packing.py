"""SIMD packing: pure slot arithmetic, no cryptography.

Vocabulary used everywhere in this project:
    d  embedding dimension            p  d padded up to a power of two
    S  slots per ciphertext (N/2)     B  documents per packed batch = S // p
    M  number of documents            T  number of batches = ceil(M / B)

Block layout (S=16, p=4, B=4):

    query     q0 q1 q2 q3 | q0 q1 q2 q3 | q0 q1 q2 q3 | q0 q1 q2 q3
    documents a0 a1 a2 a3 | b0 b1 b2 b3 | c0 c1 c2 c3 | d0 d1 d2 d3

After one slot-wise multiplication and log2(p) rotate-and-add rounds, slot b*p holds
document b's score. Every other slot holds a sum straddling two documents: garbage.
"""

from __future__ import annotations

import numpy as np


def next_power_of_two(dimension: int) -> int:
    """Smallest power of two >= dimension."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    return 1 << (int(dimension) - 1).bit_length()


def calculate_batch_capacity(slots: int, dimension: int) -> int:
    """B = S // p, the number of documents that fit in one ciphertext."""
    p = next_power_of_two(dimension)
    if p > slots:
        raise ValueError(f"padded dimension {p} exceeds the {slots} available slots")
    return slots // p


def pad_embedding(vector: np.ndarray, padded_dimension: int) -> np.ndarray:
    """Zero-pad. Padding adds only 0*x terms, so dot products are unchanged."""
    vector = np.asarray(vector, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError("expected a 1-D embedding")
    if len(vector) > padded_dimension:
        raise ValueError(f"embedding of length {len(vector)} does not fit in {padded_dimension}")
    out = np.zeros(padded_dimension)
    out[: len(vector)] = vector
    return out


def pack_query(query: np.ndarray, slots: int) -> np.ndarray:
    """Repeat the padded query to fill every block."""
    p = next_power_of_two(len(query))
    return np.tile(pad_embedding(query, p), calculate_batch_capacity(slots, len(query)))


def pack_document_batch(documents: np.ndarray, slots: int) -> np.ndarray:
    """Lay up to B documents side by side; unused blocks stay zero."""
    documents = np.asarray(documents, dtype=np.float64)
    if documents.ndim != 2 or len(documents) == 0:
        raise ValueError("expected a non-empty 2-D batch of documents")
    count, d = documents.shape
    capacity = calculate_batch_capacity(slots, d)
    if count > capacity:
        raise ValueError(f"{count} documents exceed the batch capacity of {capacity}")
    p = next_power_of_two(d)
    out = np.zeros(slots)
    for b in range(count):
        out[b * p : b * p + d] = documents[b]
    return out


def extract_block_scores(slot_values: np.ndarray, padded_dimension: int, count: int) -> np.ndarray:
    """Read block-start slots 0, p, 2p, ... for the `count` real documents only."""
    slot_values = np.asarray(slot_values)
    if count * padded_dimension > len(slot_values):
        raise ValueError("more documents requested than blocks available")
    return slot_values[np.arange(count) * padded_dimension]


def reduction_shifts(padded_dimension: int) -> list[int]:
    """Rotate-and-add shifts 1, 2, 4, ..., p/2: log2(p) of them."""
    if padded_dimension < 1 or padded_dimension & (padded_dimension - 1):
        raise ValueError("padded dimension must be a power of two")
    return [1 << i for i in range(padded_dimension.bit_length() - 1)]


def theoretical_counts(method: str, num_docs: int, dimension: int, slots: int) -> dict[str, int]:
    """Operation counts predicted on paper. Tests check these against the live counters."""
    p = next_power_of_two(dimension)
    rounds = len(reduction_shifts(p))
    capacity = calculate_batch_capacity(slots, dimension)
    if method == "naive":
        batches = num_docs
    elif method == "packed":
        batches = -(-num_docs // capacity)
    elif method == "diagonal":
        groups = -(-num_docs // slots)
        n1, n2 = bsgs_split(p)
        # Upper bound: diagonals consisting only of padding zeros are skipped.
        return {"multiplications": groups * p, "rotations": (n1 - 1) + groups * (n2 - 1),
                "additions": groups * (p - 1), "result_ciphertexts": groups}
    else:
        raise ValueError(f"unknown method {method!r}")
    return {"multiplications": batches, "rotations": batches * rounds,
            "additions": batches * rounds, "result_ciphertexts": batches}


# --- Diagonal (Halevi-Shoup) layout, used by diagonal_search.py -----------------------


def bsgs_split(padded_dimension: int) -> tuple[int, int]:
    """Baby-step/giant-step split p = n1 * n2 with n1 >= n2, both powers of two."""
    rounds = len(reduction_shifts(padded_dimension))
    n1 = 1 << ((rounds + 1) // 2)
    return n1, padded_dimension // n1


def pack_diagonal(documents: np.ndarray, k: int, slots: int) -> np.ndarray:
    """k-th generalized diagonal of up to S documents: slot j holds documents[j, (j+k) mod p].

    Multiplying it by the query rotated left by k (slot j = q[(j+k) mod p]) yields one
    term of document j's dot product; summing over k = 0..p-1 yields the whole score.
    """
    documents = np.asarray(documents, dtype=np.float64)
    count, d = documents.shape
    if count > slots:
        raise ValueError(f"{count} documents exceed {slots} slots")
    rows = np.arange(count)
    cols = (rows + k) % next_power_of_two(d)
    out = np.zeros(slots)
    real = cols < d  # columns >= d are zero padding
    out[rows[real]] = documents[rows[real], cols[real]]
    return out
