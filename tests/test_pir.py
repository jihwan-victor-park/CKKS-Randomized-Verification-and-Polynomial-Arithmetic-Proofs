"""PIR: exact retrieval, fixed message sizes, key separation, and integrity via Merkle."""

from __future__ import annotations

import numpy as np
import pytest

from ciphersearch.commitments import AuthenticatedDatabase, verify_record
from ciphersearch.pir import (BfvParams, PirClient, PirDatabase, PirServer, decode_payload,
                              encode_payload)
from ciphersearch.pir.database import slots_to_payload
from ciphersearch.pir.protocol import layout

SMALL = BfvParams(ring_dimension=4096, bytes_per_slot=2)  # fast ring for multi-chunk tests


def make_db(n: int, seed: int = 0, long_text: int = 0):
    rng = np.random.default_rng(seed)
    texts = [f"document {i} " + "x" * int(rng.integers(0, 60)) for i in range(n)]
    if long_text:
        texts[n // 2] = "y" * long_text
    emb = rng.normal(size=(n, 16)).astype(np.float32)
    db = AuthenticatedDatabase.build([f"d{i}" for i in range(n)], texts, emb, "v-test", "m", "r")
    payloads = [encode_payload(*db.prove(i)[:1], texts[i], db.prove(i)[1]) for i in range(n)]
    return db, texts, payloads


def run(payloads, params=BfvParams(), pack=True):
    pdb = PirDatabase(payloads, params.bytes_per_slot, params.row_slots, pack=pack)
    server = PirServer(pdb, params)
    server.precompute()
    client = PirClient(len(payloads), pdb.slots_per_record, pdb.records_per_column, params)
    server.load_galois_keys(client.galois_keys_bytes())
    return pdb, server, client


def test_payload_roundtrip_and_framing():
    db, texts, payloads = make_db(5)
    record, text, proof = decode_payload(payloads[3])
    assert text == texts[3] and record.index == 3 and proof.index == 3
    with pytest.raises(ValueError):
        decode_payload(payloads[3] + b"\x00")
    with pytest.raises(ValueError):
        decode_payload(payloads[3][:-1])


def test_slot_packing_roundtrip():
    pdb = PirDatabase([b"abc", b"", b"\xff" * 10], bytes_per_slot=3, row_slots=64)
    for i, p in enumerate([b"abc", b"", b"\xff" * 10]):
        column, start = pdb.locate(i)
        assert slots_to_payload(pdb.slots[column, start : start + pdb.slots_per_record], 3) == p
    assert pdb.records_per_column == 64 // pdb.slots_per_record


@pytest.mark.parametrize("pack", [True, False])
def test_every_index_is_retrieved_exactly(pack):
    db, texts, payloads = make_db(37)
    manifest = db.manifest("t", "t", (16,))
    pdb, server, client = run(payloads, pack=pack)
    for i in range(37):
        payload = client.decode(server.answer(client.query(i)), i)
        assert payload == payloads[i]
        record, text, proof = decode_payload(payload)
        assert verify_record(manifest, i, record, proof, text) == (True, "ok")
    assert min(client.last_noise_budget) > 0


def test_multiple_chunks_on_small_ring():
    _, _, payloads = make_db(SMALL.row_slots + 5, seed=1)
    pdb, server, client = run(payloads, SMALL, pack=False)
    assert server.shape["chunks"] == 2
    for i in (0, SMALL.row_slots - 1, SMALL.row_slots, SMALL.row_slots + 4):
        assert client.decode(server.answer(client.query(i)), i) == payloads[i]


def test_long_record_spans_output_groups():
    _, _, payloads = make_db(9, long_text=SMALL.row_slots * 2 * 2)  # > one ciphertext of slots
    pdb, server, client = run(payloads, SMALL)
    assert server.shape["groups"] >= 2
    for i in (0, 4, 8):
        assert client.decode(server.answer(client.query(i)), i) == payloads[i]


def test_message_sizes_do_not_depend_on_the_index():
    """Same number of ciphertexts for every index. SEAL compresses serialized ciphertexts, so
    byte counts vary slightly; the variation is a function of a ciphertext that is (by IND-CPA)
    indistinguishable across indices, and stays well under 1%."""
    _, _, payloads = make_db(20)
    pdb, server, client = run(payloads)
    q_sizes, a_sizes = [], []
    for i in range(20):
        q = client.query(i)
        a = server.answer(q)
        assert len(q) == server.shape["chunks"] and len(a) == server.shape["groups"]
        q_sizes.append(sum(map(len, q)))
        a_sizes.append(sum(map(len, a)))
    for sizes in (q_sizes, a_sizes):
        assert (max(sizes) - min(sizes)) / np.mean(sizes) < 0.01


def test_server_has_no_secret_key_material():
    _, _, payloads = make_db(4)
    pdb, server, client = run(payloads)
    names = {type(v).__name__ for v in vars(server).values()}
    assert not names & {"SecretKey", "Decryptor", "KeyGenerator", "Encryptor"}


def test_wrong_query_shape_is_refused():
    _, _, payloads = make_db(4)
    pdb, server, client = run(payloads)
    with pytest.raises(ValueError):
        server.answer(client.query(0) * 2)


def test_tampered_database_is_detected_by_merkle_not_by_pir():
    db, texts, payloads = make_db(12)
    manifest = db.manifest("t", "t", (16,))
    forged = list(payloads)
    rec, text, proof = decode_payload(payloads[5])
    forged[5] = encode_payload(rec, text.replace("document", "forged!!"), proof)
    pdb, server, client = run(forged)
    record, text, proof = decode_payload(client.decode(server.answer(client.query(5)), 5))
    ok, reason = verify_record(manifest, 5, record, proof, text)
    assert not ok and "digest" in reason


def test_layout_matches_operation_counts():
    _, _, payloads = make_db(100)
    pdb, server, client = run(payloads, pack=False)
    shape = layout(pdb.num_columns, pdb.column_slots, BfvParams())
    server.answer(client.query(7))
    assert server.stats.count["multiply_plain"] == shape["period"] * shape["chunks"]
    assert server.stats.count["rotate"] == (shape["n1"] - 1) + (shape["n2"] - 1)
