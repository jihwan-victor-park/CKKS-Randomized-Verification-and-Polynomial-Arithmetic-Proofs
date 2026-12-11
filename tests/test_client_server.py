"""The server really is a separate process, and really cannot decrypt."""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import ciphersearch
from ciphersearch import protocol
from ciphersearch.client import SearchClient
from ciphersearch.packing import pack_query
from ciphersearch.plaintext import normalize_embeddings
from conftest import TOLERANCE

SRC = Path(ciphersearch.__file__).parent
SERVER_MODULES = ["server", "ckks_backend", "methods", "naive_search", "packed_search",
                  "diagonal_search", "packing", "plaintext", "protocol", "config",
                  "commitments/merkle", "commitments/manifest", "commitments/serialization",
                  "security/adversary", "security/malicious_server"]
SECRET_APIS = {"KeyGenerator", "SecretKey", "Decryptor", "Encryptor", "secret_key"}


@pytest.fixture(scope="module")
def documents():
    return np.random.default_rng(7).normal(size=(50, 256))


@pytest.fixture(scope="module")
def server(tmp_path_factory, documents):
    tmp = tmp_path_factory.mktemp("server")
    np.save(tmp / "docs.npy", documents)
    log_path = tmp / "server.log"
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "ciphersearch.server", "--embeddings", str(tmp / "docs.npy")],
            stdout=subprocess.PIPE, stderr=log, text=True)
        ready = process.stdout.readline().split()
        yield f"http://127.0.0.1:{ready[1]}", log_path
        process.terminate()
        process.wait(timeout=10)


@pytest.mark.parametrize("method", ["naive", "packed", "diagonal"])
def test_search_across_processes(server, documents, method):
    url, _ = server
    query = np.random.default_rng(8).normal(size=256)
    result = SearchClient(url, 256, [method]).search(query, k=5, method=method)
    expected = normalize_embeddings(documents) @ normalize_embeddings(query)
    assert np.max(np.abs(result["all_scores"] - expected)) < TOLERANCE
    assert result["indices"].tolist() == np.argsort(-expected)[:5].tolist()


def test_dimension_reduction_across_processes(server, documents):
    query = np.random.default_rng(9).normal(size=256)
    result = SearchClient(server[0], 64).search(query)
    expected = normalize_embeddings(documents[:, :64]) @ normalize_embeddings(query[:64])
    assert np.max(np.abs(result["all_scores"] - expected)) < TOLERANCE


def test_two_clients_share_a_server(server, documents):
    query = np.random.default_rng(10).normal(size=256)
    a, b = SearchClient(server[0], 256), SearchClient(server[0], 256)
    for c in (a, b, a):
        assert np.allclose(c.search(query)["all_scores"],
                           normalize_embeddings(documents) @ normalize_embeddings(query), atol=TOLERANCE)


def test_server_rejects_garbage_and_keeps_running(server, documents):
    with pytest.raises(RuntimeError):
        protocol.post(f"{server[0]}/search", {"session": "nope", "method": "packed", "dimension": 8}, [b"x"])
    assert SearchClient(server[0], 256).num_docs == len(documents)


def test_server_code_never_references_secret_key_apis():
    """No module the server imports can create, load or use a secret key."""
    for name in SERVER_MODULES:
        tree = ast.parse((SRC / f"{name}.py").read_text())
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not used & SECRET_APIS, f"{name}.py uses {used & SECRET_APIS}"


@pytest.mark.parametrize("module", ["ciphersearch.server", "ciphersearch.security.malicious_server"])
def test_server_process_does_not_import_the_client_module(module):
    code = (f"import sys, {module}; "
            "sys.exit(any(m == 'ciphersearch.client' or m.startswith('ciphersearch.verification')"
            " for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_requests_contain_no_secret_key_and_no_plaintext_query(monkeypatch, server):
    """Capture every byte the client sends and look for things that must not be there."""
    from ciphersearch.ckks_backend import to_bytes
    sent, real_post = [], protocol.post

    def spy(url, meta, blobs=()):
        sent.append((meta, list(blobs)))
        return real_post(url, meta, blobs)

    monkeypatch.setattr(protocol, "post", spy)
    query = np.random.default_rng(11).normal(size=256)
    c = SearchClient(server[0], 256)
    c.search(query)

    wire = b"".join(protocol.pack(meta, blobs) for meta, blobs in sent)
    secret = to_bytes(c.crypto._keygen.secret_key())
    normalized = normalize_embeddings(query)
    assert secret[64:192] not in wire
    assert normalized.tobytes() not in wire
    assert normalized.astype(np.float32).tobytes() not in wire
    assert pack_query(normalized, 4096).tobytes() not in wire
    # Metadata is limited to public fields.
    assert {k for meta, _ in sent for k in meta} <= {"ckks", "session", "method", "methods", "dimension"}


def test_server_response_is_ciphertext_the_server_cannot_read(server, documents):
    """Results are valid only under the client's key; another key decrypts to noise."""
    from ciphersearch.client import ClientCrypto
    query = np.random.default_rng(12).normal(size=256)
    c = SearchClient(server[0], 256)
    _, blobs = protocol.post(f"{server[0]}/search",
                             {"session": c.session, "method": "packed", "dimension": 256},
                             [c.crypto.encrypt_query_bytes(normalize_embeddings(query))])
    outsider = ClientCrypto(c.params)
    values = outsider.decrypt(outsider.ev.load_ciphertext(blobs[0]))
    expected = normalize_embeddings(documents) @ normalize_embeddings(query)
    assert np.max(np.abs(values[::256] - expected[:16])) > 1


def test_server_log_shows_only_permitted_information(server, documents):
    url, log_path = server
    query = np.random.default_rng(13).normal(size=256)
    result = SearchClient(url, 256).search(query)
    text = log_path.read_text()
    assert "encrypted query" in text and "batches" in text
    for score in result["scores"]:
        assert f"{score:.4f}" not in text
    assert "secret" not in text.lower()


def test_protocol_round_trip_and_truncation():
    meta, blobs = protocol.unpack(protocol.pack({"a": 1}, [b"xy", b""]))
    assert meta == {"a": 1} and blobs == [b"xy", b""]
    with pytest.raises(ValueError):
        protocol.unpack(protocol.pack({}, [b"abcdef"])[:-2])
