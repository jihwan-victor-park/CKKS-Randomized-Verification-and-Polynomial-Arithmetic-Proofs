"""Experiment 7: full queries against a REAL separate server process over loopback HTTP.

Includes what the microbenchmarks leave out: local query embedding, serialization,
transport and decryption. Loopback has no realistic network latency, so byte counts are
reported too. Documents are encoded when the session opens, before any query is timed, and
the first queries to each server are discarded as warm-up.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from common import ROOT, Recorder, parse_config
from ciphersearch.client import SearchClient
from ciphersearch.datasets import RetrievalDataset
from ciphersearch.embeddings import Embedder

SCHEMA = ["method", "dimension", "document_count", "query", "embedding_ms", "encrypt_ms", "round_trip_ms",
          "server_eval_ms", "decrypt_ms", "topk_ms", "total_ms", "query_bytes", "result_bytes",
          "result_ciphertexts", "evaluation_key_bytes", "keygen_ms"]


def main() -> None:
    cfg = parse_config()
    c, rec = cfg["end_to_end"], Recorder(cfg, "end_to_end", SCHEMA)
    data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
    embeddings = np.load(ROOT / "data" / "embeddings" / "documents.npy")
    embedder = Embedder()
    embedder.embed_queries(["warm up"])

    runs = [(c["documents"], c["dimension"], m) for m in ("naive", "packed", "diagonal")]
    runs += [(len(embeddings), d, m) for d in c["large_dimensions"] for m in ("packed", "diagonal")]
    for size, dim, method in runs:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "docs.npy"
            np.save(path, embeddings[:size])
            server = subprocess.Popen(
                [sys.executable, "-m", "ciphersearch.server", "--embeddings", str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            try:
                port = server.stdout.readline().split()[1]
                client = SearchClient(f"http://127.0.0.1:{port}", dim, [method], cfg["ckks"])
                for i in range(c["warmup"] + c["queries"]):
                    t0 = time.perf_counter_ns()
                    vector = embedder.embed_queries([data.query_texts[i]])[0]
                    embed_ms = (time.perf_counter_ns() - t0) / 1e6
                    r = client.search(vector, method=method)
                    if i >= c["warmup"]:
                        rec.add(method=method, dimension=dim, document_count=size, query=data.query_ids[i],
                                embedding_ms=embed_ms, evaluation_key_bytes=client.evaluation_key_bytes,
                                keygen_ms=client.keygen_ms,
                                **{f: r[f] for f in SCHEMA if f in r and f != "total_ms"},
                                total_ms=embed_ms + r["total_ms"])
            finally:
                server.terminate()
                server.wait(timeout=10)
        print(f"[end_to_end] {method} M={size} d={dim} done", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
