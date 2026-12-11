"""Slot arithmetic only: the algorithm is checked exactly here, without CKKS noise."""

import numpy as np
import pytest

from ciphersearch.packing import (bsgs_split, calculate_batch_capacity, extract_block_scores,
                                  next_power_of_two, pack_diagonal, pack_document_batch, pack_query,
                                  pad_embedding, reduction_shifts, theoretical_counts)


def rotate_and_add(v, p):
    """Plaintext simulation of the encrypted reduction."""
    for shift in reduction_shifts(p):
        v = v + np.roll(v, -shift)
    return v


@pytest.mark.parametrize("d,p", [(1, 1), (2, 2), (3, 4), (64, 64), (100, 128), (768, 1024)])
def test_next_power_of_two(d, p):
    assert next_power_of_two(d) == p


def test_padding_preserves_dot_products():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5), rng.normal(size=5)
    assert pad_embedding(a, 8) @ pad_embedding(b, 8) == pytest.approx(a @ b)
    assert pad_embedding(a, 8)[5:].tolist() == [0, 0, 0]


def test_worked_example_from_the_docs():
    q = np.array([1, 2, 3, 4])
    docs = np.array([[5, 6, 7, 8], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]])
    packed_q, packed_d = pack_query(q, 16), pack_document_batch(docs, 16)
    assert packed_q.tolist() == [1, 2, 3, 4] * 4
    assert packed_d.tolist() == [5, 6, 7, 8, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    out = rotate_and_add(packed_q * packed_d, 4)
    assert extract_block_scores(out, 4, 4).tolist() == [70, 10, 20, 30]
    assert out[1] != 70  # slot 1 straddles two documents and is not a score


@pytest.mark.parametrize("count", [1, 3, 4])  # single, partial, full batch
@pytest.mark.parametrize("d", [8, 5])         # power of two, not
def test_reduction_equals_matrix_product(count, d):
    rng = np.random.default_rng(count * d)
    q, docs = rng.normal(size=d), rng.normal(size=(count, d))
    out = rotate_and_add(pack_query(q, 32) * pack_document_batch(docs, 32), 8)
    assert np.allclose(extract_block_scores(out, 8, count), docs @ q)


def test_induction_invariant():
    """After t rounds slot j holds v[j] + ... + v[j + 2^t - 1] (indices mod S)."""
    v = np.random.default_rng(0).normal(size=32)
    u = v.copy()
    for t, shift in enumerate(reduction_shifts(32), start=1):
        u = u + np.roll(u, -shift)
        assert np.allclose(u, [sum(v[(j + k) % 32] for k in range(2**t)) for j in range(32)])


def test_unused_blocks_are_never_extracted():
    assert len(extract_block_scores(np.arange(32.0), 8, 2)) == 2


@pytest.mark.parametrize("call", [
    lambda: pack_document_batch(np.ones((5, 8)), 32),        # too many documents
    lambda: calculate_batch_capacity(16, 17),                # dimension too large
    lambda: pad_embedding(np.ones(9), 8),
    lambda: pack_document_batch(np.empty((0, 8)), 32),
    lambda: reduction_shifts(6),
    lambda: next_power_of_two(0),
    lambda: extract_block_scores(np.ones(16), 8, 3),
])
def test_invalid_input_is_rejected(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("d,capacity,rounds", [(768, 4, 10), (512, 8, 9), (256, 16, 8),
                                               (128, 32, 7), (64, 64, 6)])
def test_capacity_table(d, capacity, rounds):
    assert calculate_batch_capacity(4096, d) == capacity
    assert len(reduction_shifts(next_power_of_two(d))) == rounds


def test_theoretical_example_from_the_docs():
    naive = theoretical_counts("naive", 1000, 256, 4096)
    packed = theoretical_counts("packed", 1000, 256, 4096)
    assert (naive["multiplications"], naive["rotations"]) == (1000, 8000)
    assert (packed["multiplications"], packed["rotations"]) == (63, 504)


@pytest.mark.parametrize("d", [4, 3])
def test_diagonals_reassemble_the_matrix_product(d):
    rng = np.random.default_rng(d)
    q, docs, slots, p = rng.normal(size=d), rng.normal(size=(11, d)), 16, 4
    packed = pack_query(q, slots)
    total = sum(pack_diagonal(docs, k, slots) * np.roll(packed, -k) for k in range(p))
    assert np.allclose(total[:11], docs @ q)


@pytest.mark.parametrize("p", [1, 2, 8, 256, 1024])
def test_bsgs_split(p):
    n1, n2 = bsgs_split(p)
    assert n1 * n2 == p and n1 >= n2
