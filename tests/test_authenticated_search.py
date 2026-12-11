"""Privacy + integrity end to end, across real processes, against honest and malicious servers."""

import json
import subprocess
import sys

import numpy as np
import pytest

from ciphersearch import protocol
from ciphersearch.commitments import AuthenticatedDatabase
from ciphersearch.embeddings import MODEL, REVISION
from ciphersearch.plaintext import normalize_embeddings
from ciphersearch.security.authenticated_search import (AuthenticatedSearchClient, TrustedState,
                                                        trusted_setup)
from ciphersearch.verification import ToleranceModel

M, DIM, VERSION = 300, 64, "fiqa-5000-v1"
TOLERANCES = {m: ToleranceModel(1e-5) for m in ("naive", "packed", "diagonal")}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("auth")
    rng = np.random.default_rng(21)
    emb = rng.normal(size=(M, 768)).astype(np.float32)
    ids, texts = [str(1000 + i) for i in range(M)], [f"financial note {i}" for i in range(M)]
    np.save(tmp / "emb.npy", emb)
    (tmp / "data.json").write_text(json.dumps({"doc_ids": ids, "doc_texts": texts}))
    manifest = AuthenticatedDatabase.build(ids, texts, emb, VERSION, MODEL, REVISION).manifest(
        "synthetic-test", "1", (DIM,))
    trusted_setup(tmp / "trusted", manifest, emb, (DIM,), challenges_per_dimension=200)
    return tmp, emb, texts


def start(tmp, attack=None):
    module = "ciphersearch.security.malicious_server" if attack else "ciphersearch.server"
    cmd = [sys.executable, "-m", module, "--embeddings", str(tmp / "emb.npy"),
           "--dataset", str(tmp / "data.json"), "--database-version", VERSION]
    if attack:
        cmd += ["--attack", attack]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return p, f"http://127.0.0.1:{p.stdout.readline().split()[1]}"


@pytest.fixture
def server(world, request):
    p, url = start(world[0], getattr(request, "param", None))
    yield url
    p.terminate()
    p.wait(timeout=10)


def client(world, url, methods=("packed",)):
    return AuthenticatedSearchClient(url, DIM, TrustedState.load(world[0] / "trusted"),
                                     TOLERANCES, methods)


def query(seed=5):
    return np.random.default_rng(seed).normal(size=768)


@pytest.mark.parametrize("method", ["packed", "diagonal"])
def test_honest_server_accepted_and_records_verify(world, server, method):
    tmp, emb, texts = world
    c = client(world, server, (method,))
    res = c.search(query(), k=5, method=method)
    assert res.status == "accepted" and res.audit.challenges_used == 4
    expected = normalize_embeddings(emb[:, :DIM].astype(float)) @ normalize_embeddings(query()[:DIM])
    assert res.indices.tolist() == np.argsort(-expected)[:5].tolist()
    records, _ = c.fetch_records(res.indices)
    assert all(r.ok for r in records) and [r.text for r in records] == [texts[i] for i in res.indices]


@pytest.mark.parametrize("server", ["promote:7:0.05"], indirect=True)
def test_promoted_score_rejected_by_audit(world, server):
    c = client(world, server)
    res = c.search(query())
    assert (res.status, res.mechanism) == ("rejected", "audit") and res.indices is None


@pytest.mark.parametrize("server", ["drop-last"], indirect=True)
def test_dropped_ciphertext_rejected_by_structure(world, server):
    res = client(world, server).search(query())
    assert (res.status, res.mechanism) == ("rejected", "structure")
    assert res.audit is None  # no secret challenge spent


@pytest.mark.parametrize("server", ["swap"], indirect=True)
def test_swapped_ciphertexts_rejected_by_audit(world, server):
    res = client(world, server).search(query())
    assert (res.status, res.mechanism) == ("rejected", "audit")


@pytest.mark.parametrize("server", ["replay"], indirect=True)
def test_replayed_answer_rejected_by_audit(world, server):
    c = client(world, server)
    assert c.search(query(1)).status == "accepted"  # first answer is genuine
    res = c.search(query(2))
    assert (res.status, res.mechanism) == ("rejected", "audit")


@pytest.mark.parametrize("server", ["database:3"], indirect=True)
def test_wrong_database_rejected_by_audit(world, server):
    res = client(world, server).search(query())
    assert (res.status, res.mechanism) == ("rejected", "audit")


@pytest.mark.parametrize("server", ["record-text:3", "stale-record:3"], indirect=True)
def test_tampered_records_fail_membership(world, server):
    c = client(world, server)
    records, _ = c.fetch_records([3, 4])
    assert [r.ok for r in records] == [False, True]


@pytest.mark.parametrize("server", ["promote:7:0.05"], indirect=True)
def test_rejection_triggers_a_new_key_and_session(world, server):
    c = client(world, server)
    old_session, old_key = c.client.session, c.client.crypto
    c.search(query())
    assert c.rekeys == 1 and c.client.session != old_session and c.client.crypto is not old_key


def test_wrong_size_database_refused_at_connect(world, tmp_path):
    tmp, emb, texts = world
    np.save(tmp_path / "emb.npy", emb[:-1])
    p = subprocess.Popen([sys.executable, "-m", "ciphersearch.server", "--embeddings",
                          str(tmp_path / "emb.npy")], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    try:
        with pytest.raises(ValueError):
            client(world, f"http://127.0.0.1:{p.stdout.readline().split()[1]}")
    finally:
        p.terminate()
        p.wait(timeout=10)


def test_no_audit_secret_ever_reaches_the_server(world, server, monkeypatch):
    sent, real_post = [], protocol.post

    def spy(url, meta, blobs=()):
        sent.append(protocol.pack(meta, list(blobs)))
        return real_post(url, meta, blobs)

    monkeypatch.setattr(protocol, "post", spy)
    c = client(world, server)
    pool = c.state.pools[DIM]
    before = set(pool.consumed_ids())
    res = c.search(query())
    c.fetch_records(res.indices[:2])
    used = [r for r in pool._records if r.challenge_id in set(pool.consumed_ids()) - before]
    wire = b"".join(sent)
    assert len(used) == 4
    for rec in used:
        assert rec.seed not in wire and rec.w.tobytes() not in wire
        assert rec.challenge_id.encode() not in wire
        assert rec.challenge(M)[:8].tobytes() not in wire
    allowed = {"ckks", "session", "method", "methods", "dimension", "request_id", "indices"}
    assert all(set(protocol.unpack(m)[0]) <= allowed for m in sent)
