"""RQ7: what integrity adds to private search, end to end, on FiQA (5,000 documents, d = 256).

One honest server process hosts the documents, records and proofs. Four client variants
run against it, interleaved per query in random order:

    original   encrypt -> server -> decrypt -> rank                      (CipherSearch v1)
    +merkle    original, then fetch the top 10 records + proofs and verify them
    +audit     structure check and randomized audit (4 fresh challenges) before ranking
    +both      audit, then records

One-time costs (trusted preprocessing) are measured separately and never added to query
latency. The first query of each variant is a warm-up and is discarded.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from common import ROOT, environment
from verification_common import RAW, write_csv

from ciphersearch.client import SearchClient
from ciphersearch.commitments import AuthenticatedDatabase, derive_dimension
from ciphersearch.config import load_config
from ciphersearch.datasets import RetrievalDataset
from ciphersearch.embeddings import MODEL, REVISION
from ciphersearch.security.authenticated_search import (AuthenticatedSearchClient, TrustedState,
                                                        load_tolerances, trusted_setup)

DIM, QUERIES, K, CHALLENGES = 256, 16, 10, 4


def main() -> None:
    params = load_config(ROOT / "configs" / "default.yaml")["ckks"]
    data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
    emb = np.load(ROOT / "data" / "embeddings" / "documents.npy")
    queries = np.load(ROOT / "data" / "embeddings" / "queries.npy")
    rng = np.random.default_rng(31)  # SIMULATION seed: query choice and variant order

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # --- one-time trusted preprocessing -------------------------------------------------
        t0 = time.perf_counter()
        db = AuthenticatedDatabase.build(data.doc_ids, data.doc_texts, emb, "fiqa-5000-v1", MODEL, REVISION)
        manifest = db.manifest("BEIR FiQA-2018 test subset", "bench")
        commit_s = time.perf_counter() - t0
        n_pool = 2 * 2 * (QUERIES + 1) * CHALLENGES  # 2 methods x 2 audited variants, warm-up included
        pool_s = trusted_setup(tmp / "trusted", manifest, emb, (DIM,), n_pool)[DIM]
        one_time = {"commit_ms": commit_s * 1e3, "pool_ms": pool_s * 1e3, "pool_challenges": n_pool,
                    "pool_ms_per_challenge": pool_s * 1e3 / n_pool,
                    "client_state_bytes_per_challenge": 32 + 8 * DIM,
                    "manifest_bytes": len(manifest.to_json()),
                    "tree_storage_bytes": 32 * db.tree.stored_hashes(),
                    "full_matrix_bytes_float32": 4 * emb.shape[0] * DIM}

        # --- the server ----------------------------------------------------------------------
        server = subprocess.Popen(
            [sys.executable, "-m", "ciphersearch.server", "--embeddings",
             str(ROOT / "data" / "embeddings" / "documents.npy"), "--dataset",
             str(ROOT / "data" / "processed" / "fiqa.json")],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        url = f"http://127.0.0.1:{server.stdout.readline().split()[1]}"
        rows = []
        try:
            for method in ("diagonal", "packed"):
                plain = SearchClient(url, DIM, (method,), params)
                auth = AuthenticatedSearchClient(url, DIM, TrustedState.load(tmp / "trusted"),
                                                 load_tolerances(ROOT / "configs" / "audit.json"),
                                                 (method,), CHALLENGES, params)
                picks = rng.choice(len(queries), QUERIES + 1, replace=False)
                for n, qi in enumerate(picks):
                    q = derive_dimension(queries[qi], DIM)
                    for variant in rng.permutation(["original", "+merkle", "+audit", "+both"]):
                        row = measure(variant, method, q, plain, auth)
                        if n > 0:
                            rows.append({"method": method, "variant": variant, "query_index": int(qi), **row})
                print(f"  {method}: done", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=10)
    write_csv("verification_overhead", rows)
    (RAW / "verification_one_time.json").write_text(json.dumps(
        {**one_time, "environment": environment()}, indent=2))
    print(json.dumps(one_time, indent=2))


def measure(variant, method, q, plain, auth) -> dict:
    out = {"audit_ms": 0.0, "records_fetch_ms": 0.0, "records_verify_ms": 0.0, "records_bytes": 0,
           "accepted": True, "records_ok": None}
    if variant in ("original", "+merkle"):
        r = plain.search(q, k=K, method=method)
        out.update(server_eval_ms=r["server_eval_ms"], base_ms=r["total_ms"])
        top = r["indices"]
    else:
        r = auth.search(q, k=K, method=method)
        t = r.timings
        out.update(server_eval_ms=t["server_eval_ms"], audit_ms=t["audit_ms"], accepted=r.status == "accepted",
                   base_ms=t["encrypt_ms"] + t["round_trip_ms"] + t["structure_and_decrypt_ms"] + t["topk_ms"])
        top = r.indices
    if variant in ("+merkle", "+both") and top is not None:
        records, rt = auth.fetch_records(top)
        out.update(**rt, records_ok=all(x.ok for x in records))
    out["total_ms"] = out["base_ms"] + out["audit_ms"] + out["records_fetch_ms"] + out["records_verify_ms"]
    return out


if __name__ == "__main__":
    main()
