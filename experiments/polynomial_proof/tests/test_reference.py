"""The Python reference for negacyclic multiplication and the circuit's bounds."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import (BN254_R, Q_32, Q_SMALL, bounds, negacyclic_mul, signed_sums,  # noqa: E402
                       witness)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1) or a % n == 0:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def test_learning_guide_example():
    # (1 + 2X)(3 + X) = 3 + 7X + 2X^2, and X^2 = -1, so the product is 1 + 7X.
    assert signed_sums([1, 2], [3, 1]) == [1, 7]
    assert negacyclic_mul([1, 2], [3, 1], 17) == [1, 7]


def test_wraparound_sign():
    # X^(N-1) * X = X^N = -1
    n, q = 4, 97
    x3, x1 = [0, 0, 0, 1], [0, 1, 0, 0]
    assert negacyclic_mul(x3, x1, q) == [q - 1, 0, 0, 0]


def naive_ring_mul(a, b, q):
    """Independent check: reduce the full product with X^N = -1 one term at a time."""
    n = len(a)
    out = [0] * n
    for i in range(n):
        for j in range(n):
            k, sign = (i + j) % n, (-1) ** ((i + j) // n)
            out[k] = (out[k] + sign * a[i] * b[j]) % q
    return out


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("q", [Q_SMALL, Q_32])
def test_matches_independent_implementation(n, q):
    rng = random.Random(n * 7 + q)
    for _ in range(5):
        a = [rng.randrange(q) for _ in range(n)]
        b = [rng.randrange(q) for _ in range(n)]
        assert negacyclic_mul(a, b, q) == naive_ring_mul(a, b, q)


@pytest.mark.parametrize("n", [4, 8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("q", [Q_SMALL, Q_32])
def test_witness_relation_and_bounds(n, q):
    bd = bounds(n, q)
    assert bd.offset % q == 0 and bd.offset >= (n - 1) * (q - 1) ** 2
    assert bd.max_rhs < BN254_R  # no wraparound in the SNARK field
    rng = random.Random(n)
    worst = [q - 1] * n  # largest possible coefficients: the extreme case for the bounds
    for a, b in [(worst, worst), ([rng.randrange(q) for _ in range(n)], [rng.randrange(q) for _ in range(n)])]:
        c, quot = witness(a, b, q)
        for s, ck, qk in zip(signed_sums(a, b), c, quot):
            assert s + bd.offset == qk * q + ck and 0 <= ck < q and 0 <= qk < 2**bd.quot_bits
        assert c == negacyclic_mul(a, b, q)


def test_moduli_are_prime():
    assert is_prime(Q_SMALL) and is_prime(Q_32)
    assert is_prime(BN254_R)
