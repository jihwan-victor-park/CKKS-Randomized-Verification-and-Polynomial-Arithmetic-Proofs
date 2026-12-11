"""The randomized linear audit: algebra, tolerance, and detection, on exact and CKKS data."""

import math

import numpy as np
import pytest

from ciphersearch.verification import (AuditBinding, Auditor, ChallengeRecord, MalformedResponse,
                                       ToleranceModel, calculate_verification_residual,
                                       calibrate_error_rms, fp_error_bound,
                                       prepare_audit_challenges, validate_scores,
                                       verify_multiple_challenges, verify_result)
from ciphersearch.verification.tolerance import (cauchy_schwarz_threshold, gamma,
                                                 l1_threshold)


def test_learning_guide_example():
    D = np.array([[1, 2], [3, 4], [5, 6]], float)
    q, r = np.array([2, 3], float), np.array([2, 1, 3], float)
    y = D @ q
    assert y.tolist() == [8, 18, 28]
    w = r @ D
    assert w.tolist() == [20, 26] and r @ y == 118 == w @ q
    assert calculate_verification_residual(r, w, q, y) == 0
    assert calculate_verification_residual(r, w, q, np.array([8, 20, 28.])) == 2  # 120 - 118


def test_orthogonal_error_escapes_a_known_challenge():
    """Educational: e = (1, -2, 0) is orthogonal to r = (2, 1, 3), so r.e = 0."""
    D = np.array([[1, 2], [3, 4], [5, 6]], float)
    q, r = np.array([2, 3], float), np.array([2, 1, 3], float)
    y_bad = D @ q + np.array([1, -2, 0])
    assert calculate_verification_residual(r, r @ D, q, y_bad) == 0  # wrong, yet accepted
    other = np.array([1, 1, 1], float)
    assert calculate_verification_residual(other, other @ D, q, y_bad) == -1  # caught


def unit(rng, *shape):
    x = rng.normal(size=shape)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    D, q = unit(rng, 400, 64), unit(rng, 64)
    binding = AuditBinding("ab" * 32, 64, 400)
    return D, q, binding, rng


def test_exact_scores_pass_with_a_tiny_tolerance(setup):
    D, q, binding, _ = setup
    pool = prepare_audit_challenges(D, 8, binding)
    res = verify_multiple_challenges(q, D @ q, pool.take(8), fp_error_bound(400, 64))
    assert res.accepted and max(map(abs, res.residuals)) <= fp_error_bound(400, 64)


def test_single_large_corruption_is_rejected(setup):
    D, q, binding, _ = setup
    tol = ToleranceModel(error_rms=1e-6)
    auditor = Auditor(prepare_audit_challenges(D, 20, binding), tol, binding, 4)
    y = D @ q
    y[123] += 0.05
    assert not auditor.audit(q, y).accepted
    assert auditor.audit(q, D @ q).accepted


def test_structural_checks_come_first(setup):
    D, q, binding, _ = setup
    auditor = Auditor(prepare_audit_challenges(D, 4, binding), ToleranceModel(1e-6), binding, 1)
    for bad in [(D @ q)[:-1], np.append(D @ q, 0.0), np.full(400, np.nan),
                np.full(400, 2.0), np.zeros((20, 20))]:
        res = auditor.audit(q, bad)
        assert not res.accepted and res.reason.startswith("malformed")
    assert auditor.pool.remaining() == 4  # no secret challenge spent on garbage
    with pytest.raises(MalformedResponse):
        validate_scores(np.arange(400), 400)  # integers are not decrypted CKKS scores


def test_auditor_refuses_a_pool_for_another_database(setup):
    D, q, binding, _ = setup
    pool = prepare_audit_challenges(D, 2, binding)
    for other in (AuditBinding("cd" * 32, 64, 400), AuditBinding("ab" * 32, 128, 400)):
        with pytest.raises(ValueError):
            Auditor(pool, ToleranceModel(1e-6), other)
    with pytest.raises(ValueError):
        prepare_audit_challenges(D[:, :32], 1, binding)


def test_tolerance_formula():
    tol = ToleranceModel(error_rms=1e-6, delta=1e-9)
    expected = math.sqrt(5000) * 1e-6 * math.sqrt(2 * math.log(2e9)) + fp_error_bound(5000, 256)
    assert tol.threshold(5000, 256) == pytest.approx(expected, rel=1e-6)
    assert fp_error_bound(10_000, 768) < 1e-7  # rounding is far below any CKKS tolerance
    assert gamma(10) == pytest.approx(10 * 2**-53, rel=1e-12)
    assert calibrate_error_rms([np.full(4, 1e-6), np.full(4, 3e-6)], safety=2) == pytest.approx(6e-6)


def test_honest_false_rejection_is_below_delta():
    """Completeness (Hoeffding): with ||eta||_2 = B exactly, rejections stay below delta."""
    rng = np.random.default_rng(1)
    M, delta = 2000, 0.05
    tol = ToleranceModel(error_rms=1e-5, delta=delta)
    eta = rng.normal(size=M)
    eta *= tol.error_norm_bound(M) / np.linalg.norm(eta)  # worst allowed honest error
    from ciphersearch.verification import expand_challenge
    import secrets
    rejected = sum(abs(expand_challenge(secrets.token_bytes(32), M) @ eta) > tol.threshold(M, 8)
                   for _ in range(2000))
    assert rejected / 2000 <= delta


def test_soundness_bound_for_a_fixed_single_coordinate_error():
    """Pr[accept] <= tau / ||e||_inf: with |e_j| = 10 tau, about 10% pass one challenge."""
    import secrets
    from ciphersearch.verification import expand_challenge
    M, tau, trials = 500, 1e-4, 4000
    e = np.zeros(M)
    e[17] = 10 * tau
    passed = sum(abs(expand_challenge(secrets.token_bytes(32), M) @ e) <= tau for _ in range(trials))
    bound = 0.1 + 2**-53
    assert passed / trials <= bound + 3 * math.sqrt(bound * (1 - bound) / trials)
    assert passed / trials >= 0.05  # and the bound is nearly tight for this error shape


def test_deterministic_thresholds_are_much_looser():
    from ciphersearch.verification import expand_challenge
    r = expand_challenge(bytes(32), 5000)
    B = math.sqrt(5000) * 1e-6
    hoeffding = ToleranceModel(1e-6).threshold(5000, 256)
    assert cauchy_schwarz_threshold(r, B) > 5 * hoeffding
    assert l1_threshold(r, 4e-6) > cauchy_schwarz_threshold(r, B)


def test_verify_result_reports_residual_only_to_the_caller(setup):
    D, q, binding, _ = setup
    (rec,) = prepare_audit_challenges(D, 1, binding).take(1)
    ok, residual = verify_result(q, D @ q, rec, 1e-9)
    assert ok and abs(residual) < 1e-9
    assert "residual" not in repr(verify_multiple_challenges(q, D @ q, [rec], 1e-9))


@pytest.mark.parametrize("method", ["naive", "packed", "diagonal"])
def test_real_ckks_scores_pass_and_corrupted_ones_fail(run_search, make_vectors, method):
    """End to end on actual CKKS output, for every search method."""
    query, docs = make_vectors(120 if method == "naive" else 600, 64, seed=3)
    scores, _ = run_search(method, query, docs)
    binding = AuditBinding("ef" * 32, 64, len(docs))
    # 1e-5 per-score RMS is several times the largest CKKS error seen anywhere in this project.
    auditor = Auditor(prepare_audit_challenges(docs, 8, binding), ToleranceModel(1e-5), binding, 4)
    assert auditor.audit(query, scores).accepted
    bad = scores.copy()
    bad[5] += 0.02
    assert not auditor.audit(query, bad).accepted
