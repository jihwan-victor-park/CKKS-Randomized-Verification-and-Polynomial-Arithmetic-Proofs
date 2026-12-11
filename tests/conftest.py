"""Shared fixtures. Key generation is slow, so one client is reused per session."""

import numpy as np
import pytest

from ciphersearch.ckks_backend import Evaluation
from ciphersearch.client import ClientCrypto
from ciphersearch.config import CkksParams
from ciphersearch.methods import METHODS
from ciphersearch.plaintext import normalize_embeddings

# Absolute tolerance on a normalized dot product (values in [-1, 1]).
TOLERANCE = 1e-4


@pytest.fixture(scope="session")
def params():
    return CkksParams()


@pytest.fixture(scope="session")
def client(params):
    return ClientCrypto(params)


@pytest.fixture
def make_vectors():
    def make(num_docs, dimension, seed=0):
        rng = np.random.default_rng(seed)
        return (normalize_embeddings(rng.normal(size=dimension)),
                normalize_embeddings(rng.normal(size=(num_docs, dimension))))
    return make


@pytest.fixture(scope="session")
def run_search(client):
    """Full encrypt -> evaluate -> decrypt; returns (scores, operation counts)."""
    def run(method, query, documents):
        m, (num_docs, dim) = METHODS[method], documents.shape
        ev = Evaluation(client.params, client.galois_keys(m.rotation_steps(dim, client.params.slots)))
        index = m.index(ev, documents)
        results = index.evaluate(client.encrypt_query(query))
        scores = m.extract((client.decrypt(ct) for ct in results), num_docs, dim, client.params.slots)
        return scores, ev.stats.count
    return run
