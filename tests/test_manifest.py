"""Records, canonical serialization, manifest pinning, and record verification."""

import dataclasses

import numpy as np
import pytest

from ciphersearch.commitments import (AuthenticatedDatabase, DatabaseManifest, DocumentRecord,
                                      derive_dimension, load_pinned, verify_record)
from ciphersearch.commitments.serialization import embedding_bytes, field
from ciphersearch.plaintext import normalize_embeddings

MODEL, REV = "test-model", "rev-1"


def corpus(n=9, version="v1", seed=0):
    rng = np.random.default_rng(seed)
    ids = [str(100 + i) for i in range(n)]
    texts = [f"document number {i} about bonds" for i in range(n)]
    emb = rng.normal(size=(n, 768)).astype(np.float32)
    return ids, texts, emb, AuthenticatedDatabase.build(ids, texts, emb, version, MODEL, REV)


@pytest.fixture(scope="module")
def db():
    ids, texts, emb, adb = corpus()
    return ids, texts, emb, adb, adb.manifest("synthetic", "test")


def test_valid_record_verifies(db):
    ids, texts, emb, adb, manifest = db
    for i in range(len(ids)):
        record, proof = adb.prove(i)
        assert verify_record(manifest, i, record, proof, texts[i], emb[i]) == (True, "ok")


def test_modified_text_rejected(db):
    ids, texts, emb, adb, manifest = db
    record, proof = adb.prove(3)
    ok, reason = verify_record(manifest, 3, record, proof, texts[3] + " (edited)", emb[3])
    assert not ok and "digest" in reason


def test_modified_embedding_rejected(db):
    ids, texts, emb, adb, manifest = db
    record, proof = adb.prove(3)
    changed = emb[3].copy()
    changed[100] = np.nextafter(changed[100], np.float32(np.inf))  # one ulp
    assert not verify_record(manifest, 3, record, proof, texts[3], changed)[0]


def test_server_recomputed_record_for_modified_text_rejected(db):
    """A consistent forged record (digest of the edited text) fails the Merkle path."""
    ids, texts, emb, adb, manifest = db
    _, proof = adb.prove(3)
    forged = DocumentRecord.from_content("v1", 3, ids[3], "edited", emb[3], MODEL, REV)
    ok, reason = verify_record(manifest, 3, forged, proof, "edited", emb[3])
    assert not ok and "Merkle" in reason


def test_modified_doc_id_rejected(db):
    ids, texts, emb, adb, manifest = db
    record, proof = adb.prove(3)
    forged = dataclasses.replace(record, doc_id="999")
    assert not verify_record(manifest, 3, forged, proof, texts[3], emb[3])[0]


def test_wrong_index_rejected(db):
    ids, texts, emb, adb, manifest = db
    record, proof = adb.prove(3)
    assert not verify_record(manifest, 4, record, proof)[0]  # record says 3
    moved = dataclasses.replace(record, index=4)
    assert not verify_record(manifest, 4, moved, adb.prove(4)[1], texts[3], emb[3])[0]


def test_wrong_database_version_rejected(db):
    ids, texts, emb, adb, manifest = db
    record, proof = adb.prove(3)
    ok, reason = verify_record(manifest, 3, dataclasses.replace(record, database_version="v0"), proof)
    assert not ok and "version" in reason


def test_stale_snapshot_rejected(db):
    """Same document, valid proof, but from an older snapshot: the pinned root differs."""
    ids, texts, emb, adb, manifest = db
    *_, old = corpus(version="v1", seed=1)  # same version label, different contents
    record, proof = old.prove(3)
    assert not verify_record(manifest, 3, record, proof)[0]
    *_, older = corpus(version="v0")
    assert not verify_record(manifest, 3, *older.prove(3))[0]


def test_stale_manifest_rejected_by_pin(db):
    *_, manifest = db
    *_, old = corpus(version="v0")
    stale = old.manifest("synthetic", "test")
    with pytest.raises(ValueError):
        load_pinned(stale.to_json(), manifest.digest().hex())
    assert load_pinned(manifest.to_json(), manifest.digest().hex()) == manifest


def test_manifest_is_deterministic_and_binds_every_field(db):
    ids, texts, emb, adb, manifest = db
    again = corpus()[3].manifest("synthetic", "test")
    assert again.digest() == manifest.digest()
    for name, value in [("num_documents", 10), ("embedding_revision", "rev-2"),
                        ("supported_dimensions", (256,)), ("dataset_version", "x")]:
        assert dataclasses.replace(manifest, **{name: value}).digest() != manifest.digest()


def test_tree_size_comes_from_manifest(db):
    """A server cannot make the verifier use another tree size: the manifest fixes it."""
    ids, texts, emb, adb, manifest = db
    bigger = AuthenticatedDatabase.build(ids + ["x"], texts + ["x"],
                                         np.vstack([emb, emb[:1]]), "v1", MODEL, REV)
    record, proof = bigger.prove(3)
    assert not verify_record(manifest, 3, record, proof)[0]


def test_encoding_is_unambiguous():
    # Moving a character between adjacent fields changes the bytes.
    assert field(b"ab") + field(b"c") != field(b"a") + field(b"bc")
    r = DocumentRecord("v1", 0, "1", bytes(32), "m", "r", 768, bytes(32))
    assert r.encode() != dataclasses.replace(r, embedding_model="mr", embedding_revision="").encode()
    assert DocumentRecord.from_dict(r.to_dict()) == r


def test_embedding_encoding_refuses_other_dtypes():
    with pytest.raises(ValueError):
        embedding_bytes(np.zeros(4))  # float64 would be a different commitment
    with pytest.raises(ValueError):
        embedding_bytes(np.array([np.nan], dtype=np.float32))
    assert embedding_bytes(np.array([1.0], np.float32)) == b"\x00\x00\x80\x3f"  # little-endian


def test_derivation_rule_matches_server_preprocessing(db):
    _, _, emb, _, _ = db
    for d in (64, 256, 768):
        assert np.array_equal(derive_dimension(emb, d), normalize_embeddings(emb[:, :d]))
