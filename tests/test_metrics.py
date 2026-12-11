import numpy as np
import pytest

from ciphersearch.metrics import error_metrics, mrr_at_k, ndcg_at_k, recall_at_k, topk_agreement


def test_error_metrics_by_hand():
    m = error_metrics(np.array([0.0, 0, 0, 0]), np.array([1.0, -1, 0, 2]))
    assert m == {"mae": 1.0, "rmse": pytest.approx(np.sqrt(1.5)), "max_error": 2.0}


def test_topk_agreement():
    assert topk_agreement([1, 2, 3], [3, 2, 9], 3) == pytest.approx(2 / 3)
    assert topk_agreement([1, 2], [2, 1], 2) == 1  # order inside the top-k is ignored


def test_recall():
    assert recall_at_k(["a", "b", "c"], {"a", "z"}, 3) == 0.5
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k(["a", "b", "x"], {"a": 1, "b": 1}, 3) == pytest.approx(1)
    assert ndcg_at_k(["x", "y"], {"a": 1}, 2) == 0


def test_ndcg_by_hand():
    # one relevant document at rank 2 of 1 relevant: DCG = 1/log2(3), IDCG = 1
    assert ndcg_at_k(["x", "a"], {"a": 1}, 10) == pytest.approx(1 / np.log2(3))


def test_mrr():
    assert mrr_at_k(["x", "a"], {"a"}, 10) == 0.5
    assert mrr_at_k(["x"], {"a"}, 10) == 0
