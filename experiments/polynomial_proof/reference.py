"""Reference negacyclic polynomial multiplication in Z_Q[X]/(X^N + 1), and the witness
values the arithmetic circuit needs. Pure Python integers: no overflow, no floating point.

In R_Q = Z_Q[X]/(X^N + 1) we have X^N = -1, so a product term a_i b_j X^(i+j) with
i + j >= N wraps around to -a_i b_j X^(i+j-N):

    c_k = sum_{i+j=k} a_i b_j  -  sum_{i+j=k+N} a_i b_j      (mod Q)

The circuit proves this coefficient by coefficient, using integers rather than residues:

    S_k  = the signed sum above, an integer in [-(N-1-k)(Q-1)^2, (k+1)(Q-1)^2]
    T_k  = S_k + OFF, where OFF is a multiple of Q and at least (N-1)(Q-1)^2, so T_k >= 0
    T_k  = quot_k * Q + c_k   with 0 <= c_k < Q  and  0 <= quot_k < 2^QUOT_BITS

Because OFF = 0 (mod Q), c_k = T_k mod Q = S_k mod Q.
"""

from __future__ import annotations

from dataclasses import dataclass

# Educational moduli. NOT CKKS security parameters: SEAL's primes are 40-60 bits and N = 8192.
Q_SMALL = 65537                 # 2^16 + 1, prime
Q_32 = 4293918721               # 2^32 - 2^20 + 1, prime


def schoolbook_full(a: list[int], b: list[int]) -> list[int]:
    """Ordinary product of degree < N polynomials: 2N - 1 integer coefficients."""
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def signed_sums(a: list[int], b: list[int]) -> list[int]:
    """S_k = sum_{i+j=k} a_i b_j - sum_{i+j=k+N} a_i b_j, as exact integers."""
    n = len(a)
    if len(b) != n:
        raise ValueError("polynomials must have the same length N")
    full = schoolbook_full(a, b)
    return [full[k] - (full[k + n] if k + n < len(full) else 0) for k in range(n)]


def negacyclic_mul(a: list[int], b: list[int], q: int) -> list[int]:
    return [s % q for s in signed_sums(a, b)]


@dataclass(frozen=True)
class Bounds:
    n: int
    q: int
    offset: int       # OFF: multiple of Q, >= (N-1)(Q-1)^2
    quot_bits: int    # quotients lie in [0, 2^quot_bits)
    coeff_bits: int   # bits for range-checking a value in [0, Q)
    max_rhs: int      # largest possible quot * Q + c: must stay below the SNARK field modulus


def bounds(n: int, q: int) -> Bounds:
    off = q * -(-((n - 1) * (q - 1) ** 2) // q)  # q * ceil((n-1)(q-1)^2 / q)
    t_max = n * (q - 1) ** 2 + off                # (k+1)(q-1)^2 + OFF with k = n-1
    quot_max = t_max // q
    quot_bits = quot_max.bit_length()
    coeff_bits = (q - 1).bit_length()
    return Bounds(n, q, off, quot_bits, coeff_bits, (2**quot_bits - 1) * q + q - 1)


def witness(a: list[int], b: list[int], q: int) -> tuple[list[int], list[int]]:
    """(c, quotients) satisfying T_k = quot_k * Q + c_k."""
    bd = bounds(len(a), q)
    if any(not 0 <= x < q for x in a + b):
        raise ValueError("inputs must be reduced mod Q")
    c, quot = [], []
    for s in signed_sums(a, b):
        t = s + bd.offset
        assert t >= 0
        quot.append(t // q)
        c.append(t % q)
        assert quot[-1] < 2**bd.quot_bits
    return c, quot


# BN254 scalar field modulus (gnark's ecc.BN254.ScalarField()), used to check max_rhs < r.
BN254_R = 21888242871839275222246405745257275088548364400416034343698204186575808495617
