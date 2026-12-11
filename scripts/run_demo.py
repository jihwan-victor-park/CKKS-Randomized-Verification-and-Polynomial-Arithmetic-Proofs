"""Interactive demo: search financial documents without showing the server your query.

    python scripts/run_demo.py --synthetic                 # no downloads needed
    python scripts/run_demo.py "How do rising interest rates affect corporate debt?"
    python scripts/run_demo.py --compare "..."             # every method side by side
    python scripts/run_demo.py                             # prompt for queries

Starts a real, separate server process. Lines beginning with [server] are that
process's own log: everything the server gets to see.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np

from ciphersearch.client import SearchClient
from ciphersearch.config import load_config
from ciphersearch.packing import calculate_batch_capacity
from ciphersearch.plaintext import normalize_embeddings, top_k

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERY = "How do rising interest rates affect corporate debt?"
METHODS = ("plaintext", "naive", "packed", "diagonal")


def load_corpus(synthetic: bool, limit: int | None):
    """Return (document matrix, document texts, function turning a query string into a vector)."""
    if synthetic:
        rng = np.random.default_rng(0)
        docs = rng.normal(size=(limit or 500, 256))
        texts = [f"synthetic document {i}" for i in range(len(docs))]

        def embed(query: str) -> np.ndarray:
            return docs[17] + 0.5 * np.random.default_rng(1).normal(size=256)
        return docs, texts, embed

    from ciphersearch.datasets import RetrievalDataset
    from ciphersearch.embeddings import Embedder
    dataset = ROOT / "data" / "processed" / "fiqa.json"
    vectors = ROOT / "data" / "embeddings" / "documents.npy"
    if not dataset.exists() or not vectors.exists():
        sys.exit("FiQA is not prepared. Run scripts/prepare_dataset.py and scripts/prepare_embeddings.py, "
                 "or use --synthetic.")
    data, docs = RetrievalDataset.load(dataset), np.load(vectors)
    print("Loading the embedding model (local, CPU)...")
    embedder = Embedder()
    texts = [f"[{i}] {t}" for i, t in zip(data.doc_ids, data.doc_texts)]
    return docs[:limit], texts[:limit], lambda q: embedder.embed_queries([q])[0]


def show(result_ids, scores, texts) -> None:
    for rank, (i, s) in enumerate(zip(result_ids, scores), start=1):
        body = textwrap.shorten(texts[i].replace("\n", " "), width=150, placeholder="...")
        print(f"  {rank}. {s:+.4f}  {body}")


def run(method: str, vector, docs, texts, client: SearchClient | None, args) -> None:
    dim = args.dim
    print(f"\n=== {method} | d={dim} | {len(docs)} documents")
    if method == "plaintext":
        unit_docs = normalize_embeddings(docs[:, :dim])  # offline in every method, so not timed
        t0 = time.perf_counter_ns()
        ids, scores = top_k(unit_docs @ normalize_embeddings(vector[:dim]), args.k)
        print(f"  latency {(time.perf_counter_ns() - t0) / 1e6:.2f} ms  (no privacy: the server sees the query)")
        show(ids, scores, texts)
        return
    r = client.search(vector, k=args.k, method=method)
    ops, params = r["ops"]["count"], client.params
    print(f"  CKKS N={params.ring_dimension}, {params.slots} slots, "
          f"{calculate_batch_capacity(params.slots, dim) if method == 'packed' else ('1' if method == 'naive' else params.slots)} "
          f"documents per result ciphertext")
    print(f"  operations: {ops.get('multiply_plain', 0)} multiplications, {ops.get('rotate', 0)} rotations, "
          f"{ops.get('add', 0)} additions")
    print(f"  server {r['server_eval_ms']:.1f} ms | total {r['total_ms']:.1f} ms | "
          f"sent {r['query_bytes'] / 1024:.0f} KB | received {r['result_bytes'] / 1024:.0f} KB "
          f"in {r['result_ciphertexts']} ciphertext(s)")
    exact = normalize_embeddings(docs[:, :dim]) @ normalize_embeddings(vector[:dim])
    print(f"  largest error against plaintext scores: {np.max(np.abs(r['all_scores'] - exact)):.1e}")
    show(r["indices"], r["scores"], texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", nargs="?")
    parser.add_argument("--method", choices=METHODS, default="packed")
    parser.add_argument("--compare", action="store_true", help="run plaintext, packed and diagonal")
    parser.add_argument("--dim", type=int, default=256, help="embedding dimension")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--docs", type=int, default=None, help="limit the number of documents")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep client and server lines in order
    if args.method == "naive" and not args.compare and args.docs is None:
        args.docs = 500  # naive is slow and its replies are large
    methods = ["plaintext", "packed", "diagonal"] if args.compare else [args.method]

    docs, texts, embed = load_corpus(args.synthetic, args.docs)
    params = load_config(ROOT / "configs" / "default.yaml")["ckks"]
    encrypted = [m for m in methods if m != "plaintext"]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "documents.npy"
        np.save(path, docs)  # public data: the only file the server is given
        server = subprocess.Popen([sys.executable, "-m", "ciphersearch.server", "--embeddings", str(path)],
                                  stdout=subprocess.PIPE, text=True)
        try:
            client = None
            if encrypted:
                port = server.stdout.readline().split()[1]
                client = SearchClient(f"http://127.0.0.1:{port}", args.dim, encrypted, params)
                print(f"Keys generated in {client.keygen_ms:.0f} ms. The secret key stays in this process; "
                      f"{client.evaluation_key_bytes / 2**20:.1f} MB of public rotation keys uploaded once.")

            def ask(query: str) -> None:
                print("\n[client] synthetic query = document 17 plus noise, so document 17 should rank first"
                      if args.synthetic else f"\n[client] query (never leaves this process): {query!r}")
                vector = embed(query)
                for method in methods:
                    run(method, vector, docs, texts, client, args)

            if args.query or args.synthetic:
                ask(args.query or DEFAULT_QUERY)
            else:
                while query := input("\nQuery (blank to quit): ").strip():
                    ask(query)
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
