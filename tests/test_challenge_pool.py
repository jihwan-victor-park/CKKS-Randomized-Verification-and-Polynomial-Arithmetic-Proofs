"""Challenge generation, secrecy, single use, and private storage."""

import stat
import subprocess
import sys

import numpy as np
import pytest

from ciphersearch.verification import (AuditBinding, ChallengePool, PoolExhausted,
                                       compute_preprocessed_vector, expand_challenge,
                                       prepare_audit_challenges)


def test_challenge_values_lie_on_the_documented_grid():
    r = expand_challenge(b"\x01" * 32, 10_000)
    assert r.dtype == np.float64 and np.all(np.abs(r) < 1)
    k = r * 2.0**53  # exact: every value is an odd integer over 2^53
    assert np.all(k == np.round(k)) and np.all(np.round(k).astype(np.int64) % 2 != 0)
    # Roughly uniform on (-1, 1): quarter-intervals hold about a quarter each.
    counts = np.histogram(r, bins=[-1, -0.5, 0, 0.5, 1])[0] / len(r)
    assert np.allclose(counts, 0.25, atol=0.02) and abs(r.mean()) < 0.03


def test_expansion_is_deterministic_per_seed_and_differs_across_seeds():
    a, b = expand_challenge(b"a" * 32, 100), expand_challenge(b"a" * 32, 100)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, expand_challenge(b"b" * 32, 100))
    assert np.array_equal(expand_challenge(b"a" * 32, 50), a[:50])  # prefix-consistent
    with pytest.raises(ValueError):
        expand_challenge(b"short", 10)


@pytest.fixture
def pool():
    rng = np.random.default_rng(0)
    D = rng.normal(size=(50, 16))
    return D, prepare_audit_challenges(D, 5, AuditBinding("00" * 32, 16, 50))


def test_preprocessed_vector_is_r_transpose_d(pool):
    D, p = pool
    for rec in p.take(5):
        assert np.allclose(rec.w, compute_preprocessed_vector(D, rec.challenge(50)), atol=1e-12)


def test_seeds_come_from_the_os_and_are_distinct(pool):
    _, p = pool
    seeds = [r.seed for r in p.take(5)]
    assert len(set(seeds)) == 5


def test_each_challenge_is_used_once(pool):
    _, p = pool
    first, second = p.take(2), p.take(3)
    assert not {r.challenge_id for r in first} & {r.challenge_id for r in second}
    assert p.remaining() == 0
    with pytest.raises(PoolExhausted):
        p.take(1)


def test_repr_hides_secret_material(pool):
    _, p = pool
    recs = p.take(1)
    text = repr(p) + repr(recs)
    assert recs[0].seed.hex() not in text and "w=" not in text


def test_private_storage_round_trip_and_ledger(tmp_path, pool):
    D, p = pool
    p.take(2)
    p.save(tmp_path / "pool")
    assert stat.S_IMODE((tmp_path / "pool" / "challenges.npz").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "pool").stat().st_mode) == 0o700
    loaded = ChallengePool.load(tmp_path / "pool")
    assert loaded.remaining() == 3 and loaded.binding == p.binding
    used = loaded.take(1)
    # Consumption survives a restart: the ledger was appended before use.
    assert ChallengePool.load(tmp_path / "pool").remaining() == 2
    assert used[0].challenge_id in (tmp_path / "pool" / "consumed.txt").read_text()
    assert used[0].seed.hex() not in (tmp_path / "pool" / "consumed.txt").read_text()


def test_storage_is_independent_of_database_size():
    small = prepare_audit_challenges(np.ones((10, 8)), 4, AuditBinding("00" * 32, 8, 10))
    large = prepare_audit_challenges(np.ones((5000, 8)), 4, AuditBinding("00" * 32, 8, 5000))
    assert small.storage_bytes() == large.storage_bytes() == 4 * (32 + 8 * 8)


def test_server_never_imports_the_verification_package():
    code = ("import sys, ciphersearch.server; "
            "sys.exit(any(m.startswith('ciphersearch.verification') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
