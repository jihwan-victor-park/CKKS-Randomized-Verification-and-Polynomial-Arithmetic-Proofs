"""Ciphertext-level attacks (real homomorphic tampering, no key) and their detection."""

import numpy as np
import pytest

from ciphersearch.ckks_backend import Evaluation
from ciphersearch.methods import METHODS
from ciphersearch.security.adversary import (add_to_scores, drop_last, modified_database,
                                             score_location, swap)
from ciphersearch.verification import (AuditBinding, Auditor, ToleranceModel,
                                       prepare_audit_challenges)

DIM = 64


def vectors(num_docs, seed):
    rng = np.random.default_rng(seed)
    q, D = rng.normal(size=DIM), rng.normal(size=(num_docs, DIM))
    return q / np.linalg.norm(q), D / np.linalg.norm(D, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def world(client):
    out = {}
    for method in ("naive", "packed", "diagonal"):
        query, docs = vectors(70 if method == "naive" else 300, seed=11)
        m = METHODS[method]
        ev = Evaluation(client.params, client.galois_keys(m.rotation_steps(DIM, client.params.slots)))
        index = m.index(ev, docs)
        results = list(index.evaluate(client.encrypt_query(query)))
        out[method] = (query, docs, ev, results)
    return out


def decrypt(client, method, results, n):
    return METHODS[method].extract((client.decrypt(c) for c in results), n, DIM, client.params.slots)


def auditor(docs, k=4):
    binding = AuditBinding("aa" * 32, DIM, len(docs))
    return Auditor(prepare_audit_challenges(docs, 40, binding), ToleranceModel(1e-5), binding, k)


@pytest.mark.parametrize("method", ["naive", "packed", "diagonal"])
def test_server_can_shift_one_hidden_score_without_the_key(client, world, method):
    query, docs, ev, results = world[method]
    honest = decrypt(client, method, results, len(docs))
    shifted = decrypt(client, method, add_to_scores(ev, results, method, {9: 0.25}, DIM), len(docs))
    diff = shifted - honest
    assert abs(diff[9] - 0.25) < 1e-5 and np.max(np.abs(np.delete(diff, 9))) < 1e-5
    a = auditor(docs)
    assert a.audit(query, honest).accepted and not a.audit(query, shifted).accepted


def test_score_locations():
    assert score_location("naive", 5, 256, 4096) == (5, 0)
    assert score_location("packed", 17, 256, 4096) == (1, 256)  # 16 docs per ciphertext
    assert score_location("diagonal", 4097, 256, 4096) == (1, 1)


def test_dropped_ciphertext_cannot_be_decoded_into_m_scores(client, world):
    query, docs, ev, results = world["packed"]
    with pytest.raises(ValueError):
        decrypt(client, "packed", drop_last(results), len(docs))


def test_swapped_ciphertexts_permute_scores_and_fail_audit(client, world):
    query, docs, ev, results = world["packed"]
    honest = decrypt(client, "packed", results, len(docs))
    permuted = decrypt(client, "packed", swap(results, 0, 1), len(docs))
    assert np.allclose(permuted[:64], honest[64:128], atol=1e-5)  # blocks exchanged
    assert not auditor(docs).audit(query, permuted).accepted


@pytest.mark.parametrize("kind", ["replace-one", "perturb-all", "shift"])
def test_modified_database_is_caught(client, world, kind):
    query, docs, ev, _ = world["packed"]
    # Challenges are fresh os.urandom draws, so detection is probabilistic. perturb-all at the
    # benchmark's scale (1e-3) gives score errors near tau here and was accepted in 501 of 3,000
    # plaintext trials with k = 4; that rate is a measurement (benchmarks/), not a unit-test
    # property. At 3e-2 it was accepted in 0 of 3,000, so this test asserts only that regime.
    tampered = modified_database(docs, kind, np.random.default_rng(5), scale=3e-2)
    index = METHODS["packed"].index(ev, tampered)
    scores = decrypt(client, "packed", list(index.evaluate(client.encrypt_query(query))), len(docs))
    error = np.max(np.abs(scores - docs @ query))
    result = auditor(docs).audit(query, scores)
    assert not result.accepted, f"{kind}: max score error {error:.1e}"


def test_replayed_answer_fails_audit(client, world):
    query, docs, ev, results = world["diagonal"]
    other_query, _ = vectors(1, seed=99)
    old = decrypt(client, "diagonal", results, len(docs))
    assert not auditor(docs).audit(other_query, old).accepted


def test_answer_under_someone_elses_key_is_rejected(world):
    """Ciphertexts from another key decrypt to noise: caught by the |score| <= 1 check."""
    from ciphersearch.client import ClientCrypto
    query, docs, _, results = world["packed"]
    other = ClientCrypto()
    garbage = METHODS["packed"].extract((other.decrypt(c) for c in results), len(docs), DIM, 4096)
    result = auditor(docs).audit(query, garbage)
    assert not result.accepted and result.reason.startswith("malformed")
