import numpy as np
import pytest

from ciphersearch.methods import METHODS
from ciphersearch.packing import theoretical_counts
from ciphersearch.plaintext import normalize_embeddings, top_k
from conftest import TOLERANCE

# (documents, dimension): single doc, partial batch, exactly full, several batches
# with a partial last one, and non-power-of-two dimensions.
SHAPES = [(1, 128), (3, 256), (16, 256), (37, 256), (70, 100), (9, 768)]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_numpy(run_search, make_vectors, method, shape):
    q, docs = make_vectors(*shape)
    scores, _ = run_search(method, q, docs)
    assert len(scores) == len(docs)  # padded fake documents never appear
    assert np.max(np.abs(scores - docs @ q)) < TOLERANCE


@pytest.mark.parametrize("seed", range(3))
def test_all_methods_agree_across_seeds(run_search, make_vectors, seed):
    q, docs = make_vectors(40, 128, seed)
    scores = [run_search(m, q, docs)[0] for m in METHODS]
    for s in scores[1:]:
        assert np.max(np.abs(s - scores[0])) < 2 * TOLERANCE


@pytest.mark.parametrize("method", METHODS)
def test_zero_and_negative_coordinates(run_search, method):
    q = normalize_embeddings(np.array([0, -1.0, 0, 2.0]))
    docs = normalize_embeddings(np.array([[0, -1.0, 0, 2.0], [0, 1, 0, -2], [1, 0, 1, 0]]))
    scores, _ = run_search(method, q, docs)
    assert np.allclose(scores, [1, -1, 0], atol=TOLERANCE)


@pytest.mark.parametrize("method", METHODS)
def test_ranking_matches_when_scores_are_separated(run_search, method):
    # document i is at angle proportional to a shuffled rank, so gaps far exceed noise
    angles = np.random.default_rng(0).permutation(20) * 0.05
    docs = np.zeros((20, 64))
    docs[:, 0], docs[:, 1] = np.cos(angles), np.sin(angles)
    q = np.zeros(64)
    q[0] = 1.0
    scores, _ = run_search(method, q, docs)
    assert top_k(scores, 20)[0].tolist() == top_k(docs @ q, 20)[0].tolist()


@pytest.mark.parametrize("method", ["naive", "packed"])
def test_observed_operation_counts_match_theory(run_search, make_vectors, method):
    q, docs = make_vectors(37, 256)
    _, count = run_search(method, q, docs)
    expected = theoretical_counts(method, 37, 256, 4096)
    assert count["multiply_plain"] == expected["multiplications"]
    assert count["rotate"] == expected["rotations"]
    assert count["add"] == expected["additions"]


def test_diagonal_counts_never_exceed_theory(run_search, make_vectors):
    q, docs = make_vectors(37, 256)
    _, count = run_search("diagonal", q, docs)
    expected = theoretical_counts("diagonal", 37, 256, 4096)
    assert count["multiply_plain"] <= expected["multiplications"]
    assert count["rotate"] <= expected["rotations"]


def test_packing_uses_fewer_operations(run_search, make_vectors):
    q, docs = make_vectors(32, 256)
    naive, packed = run_search("naive", q, docs)[1], run_search("packed", q, docs)[1]
    assert packed["rotate"] * 16 == naive["rotate"]


def test_diagonal_spans_multiple_groups(client):
    """More documents than slots: needs a small ring to stay fast (S = 2048)."""
    from ciphersearch.ckks_backend import Evaluation
    from ciphersearch.client import ClientCrypto
    from ciphersearch.config import CkksParams
    params = CkksParams(ring_dimension=4096, modulus_bits=(40, 28, 40), scale_bits=28)
    c, m = ClientCrypto(params), METHODS["diagonal"]
    rng = np.random.default_rng(0)
    docs, q = normalize_embeddings(rng.normal(size=(2100, 16))), normalize_embeddings(rng.normal(size=16))
    ev = Evaluation(params, c.galois_keys(m.rotation_steps(16, params.slots)))
    scores = m.extract((c.decrypt(ct) for ct in m.index(ev, docs).evaluate(c.encrypt_query(q))),
                       2100, 16, params.slots)
    assert np.max(np.abs(scores - docs @ q)) < 1e-2  # 28-bit scale: deliberately low precision
