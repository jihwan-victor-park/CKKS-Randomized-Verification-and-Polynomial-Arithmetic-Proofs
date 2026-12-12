"""E6: cost of private record retrieval (PIR) vs fetching by index vs downloading everything.

In one process, with every message serialized, so server time is pure computation:

    large records   FiQA payloads padded to 12,288 B (one BFV ciphertext), M = 100, 1,000, 4,096.
                    M = 10,000 was planned but not run: its ~3.2 GB of precomputed plaintexts did
                    not fit the measurement machine, whose swap was nearly full. M = 5,000 with
                    the same layout is measured end to end in v3_architectures (FiQA, D).
    small records   synthetic email payloads, several packed per column, M = 100 ... 10,000

Baselines are computed from the same payloads: an index fetch transfers one payload (and
reveals the index); a full download transfers all of them once (and reveals nothing per query).

    python benchmarks/v3_pir_scaling.py [--fetches 5]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import psutil

from v3_common import corpus_at, write_csv
from ciphersearch.commitments import AuthenticatedDatabase, verify_record
from ciphersearch.embeddings import MODEL, REVISION
from ciphersearch.pir import BfvParams, PirClient, PirDatabase, PirServer, decode_payload, encode_payload


def payloads_for(name: str, size: int | None):
    c = corpus_at(name, size)
    db = AuthenticatedDatabase.build(c["doc_ids"], c["doc_texts"], c["embeddings"], f"{name}-pir",
                                     MODEL, REVISION)
    out = [encode_payload(db.prove(i)[0], c["doc_texts"][i], db.prove(i)[1]) for i in range(len(c["doc_ids"]))]
    return out, db.manifest(name, "pir", (768,))


def measure(label: str, payloads: list[bytes], manifest, record_bytes, fetches: int, cycled: bool) -> dict:
    params = BfvParams()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    pdb = PirDatabase(payloads, params.bytes_per_slot, params.row_slots, record_bytes)
    server = PirServer(pdb, params)
    pre_s = server.precompute()
    client = PirClient(len(payloads), pdb.slots_per_record, pdb.records_per_column, params)
    t0 = time.perf_counter()
    keys = client.galois_keys_bytes()
    keygen_ms = (time.perf_counter() - t0) * 1e3
    server.load_galois_keys(keys)
    rng = np.random.default_rng(len(payloads))
    targets = rng.choice(len(payloads), size=fetches + 1, replace=False)
    q_ms, s_ms, d_ms, up, down, ok, budget = [], [], [], [], [], [], []
    for n, idx in enumerate(targets):
        t0 = time.perf_counter()
        query = client.query(int(idx))
        t1 = time.perf_counter()
        answer = server.answer(query)
        t2 = time.perf_counter()
        payload = client.decode(answer, int(idx))
        t3 = time.perf_counter()
        exact = payload == payloads[idx]
        if manifest is not None and not cycled:
            rec, text, proof = decode_payload(payload)
            exact = exact and verify_record(manifest, int(idx), rec, proof, text)[0]
        if n == 0:
            continue  # warm-up
        q_ms.append((t1 - t0) * 1e3)
        s_ms.append((t2 - t1) * 1e3)
        d_ms.append((t3 - t2) * 1e3)
        up.append(sum(map(len, query)))
        down.append(sum(map(len, answer)))
        ok.append(exact)
        budget.append(min(client.last_noise_budget))
    sizes = np.array([len(p) for p in payloads])
    row = {"layout": label, "records": len(payloads), "record_bytes": pdb.record_bytes,
           "records_per_column": pdb.records_per_column, "columns": pdb.num_columns,
           "chunks": server.shape["chunks"], "period": server.shape["period"],
           "multiply_plain": int(server.stats.count["multiply_plain"]),
           "rotations": int(server.stats.count["rotate"]),
           "precompute_s": pre_s, "stored_plaintext_bytes": server.stored_plaintext_bytes(),
           "rss_growth_mb": (proc.memory_info().rss - rss0) / 2**20,
           "galois_key_bytes": len(keys), "keygen_ms": keygen_ms,
           "query_ms": float(np.median(q_ms)), "server_ms": float(np.median(s_ms)),
           "server_ms_min": float(np.min(s_ms)), "server_ms_max": float(np.max(s_ms)),
           "decode_ms": float(np.median(d_ms)), "upload_bytes": float(np.median(up)),
           "download_bytes": float(np.median(down)), "all_exact": bool(all(ok)),
           "min_noise_budget_bits": int(min(budget)), "fetches": len(s_ms),
           "index_fetch_bytes_mean": float(sizes.mean()), "full_download_bytes": int(sizes.sum()),
           "padded_database_bytes": pdb.stored_payload_bytes(), "content_cycled": cycled}
    print(f"[pir] {label} M={len(payloads)}: server {row['server_ms']:.0f} ms, up {row['upload_bytes'] / 1e3:.0f} KB, "
          f"down {row['download_bytes'] / 1e3:.0f} KB, exact={row['all_exact']}, budget {row['min_noise_budget_bits']} bits",
          flush=True)
    del server, pdb
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetches", type=int, default=5)
    args = parser.parse_args()
    rows = []
    fiqa, fiqa_manifest = payloads_for("fiqa", None)
    for m in (100, 1000, 4096):
        cycled = m > len(fiqa)
        chosen = [fiqa[i % len(fiqa)] for i in range(m)]
        # proofs come from the full 5,000-record tree; positions beyond it are cycled copies
        man = None if cycled else fiqa_manifest
        rows.append(measure("large (FiQA, 12,288 B)", chosen, man, 12_288, args.fetches, cycled))
    for m in (100, 1000, 10_000):
        payloads, manifest = payloads_for("email", m)
        rows.append(measure("small (email, packed)", payloads, manifest, None, args.fetches, False))
    write_csv("pir_scaling", rows, {"params": BfvParams().to_dict()})


if __name__ == "__main__":
    main()
