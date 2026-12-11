import numpy as np
import pytest

from ciphersearch.plaintext import (compute_plaintext_scores, normalize_embeddings,
                                    plaintext_search, top_k)


def test_normalization_gives_unit_rows():
    x = normalize_embeddings(np.random.default_rng(0).normal(size=(5, 7)))
    assert np.allclose(np.linalg.norm(x, axis=1), 1)


def test_normalized_dot_product_is_cosine_similarity():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=8), rng.normal(size=8)
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert normalize_embeddings(a) @ normalize_embeddings(b) == pytest.approx(cosine)


@pytest.mark.parametrize("bad", [np.zeros(4), np.array([[1.0, 0], [0, 0]]), np.array([np.nan, 1.0])])
def test_invalid_embeddings_are_rejected(bad):
    with pytest.raises(ValueError):
        normalize_embeddings(bad)


def test_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError):
        compute_plaintext_scores(np.ones(3), np.ones((2, 4)))


def test_top_k_breaks_ties_by_lower_index():
    ids, _ = top_k(np.array([0.5, 0.9, 0.5, 0.9]), 4)
    assert ids.tolist() == [1, 3, 0, 2]


def test_search_finds_the_identical_document():
    docs = np.eye(4)
    ids, scores = plaintext_search(np.array([0, 0, 5.0, 0]), docs, k=1)
    assert ids[0] == 2 and scores[0] == pytest.approx(1)


def test_k_larger_than_database():
    assert len(top_k(np.arange(3.0), 10)[0]) == 3
