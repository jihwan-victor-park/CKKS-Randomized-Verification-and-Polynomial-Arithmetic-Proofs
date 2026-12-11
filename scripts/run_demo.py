"""Interactive demo: search financial documents without showing the server your query.

    python scripts/run_demo.py --synthetic                 # no downloads needed
    python scripts/run_demo.py "How do rising interest rates affect corporate debt?"
    python scripts/run_demo.py --compare "..."             # every method side by side
    python scripts/run_demo.py                             # prompt for queries
    python scripts/run_demo.py --verify --compare "..."    # + Merkle records + randomized audit
    python scripts/run_demo.py --verify --simulate-tampering promote "..."   # dishonest server

Starts a real, separate server process. Lines beginning with [server] are that
process's own log: everything the server gets to see.

--verify needs trusted preprocessing (scripts/trusted_setup.py); it is run automatically
the first time. --simulate-tampering starts ciphersearch.security.malicious_server, which
really tampers with ciphertexts or records (it is not a client-side simulation).
"""

from __future__ import annotations

import argparse
import json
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
SPONSOR = 42  # the document a dishonest server promotes in --simulate-tampering promote
ATTACKS = {
    "promote": (f"promote:{SPONSOR}:0.2", "adds +0.2 to document 42's ENCRYPTED score (real ciphertext change)"),
    "replay": ("replay", "answers every query after the first with the first answer (real ciphertexts)"),
    "database": ("database", "searches a database with one document replaced (real homomorphic evaluation)"),
    "drop": ("drop-last", "returns one result ciphertext too few (real)"),
    "record": ("record-text:first", "edits the text of the first record it is asked for (real record tampering)"),
}


def load_corpus(synthetic: bool, limit: int | None):
    """Return (document matrix, document texts, function turning a query string into a vector)."""
    if synthetic:
        rng = np.random.default_rng(0)
        docs = rng.normal(size=(limit or 500, 256)).astype(np.float32)  # as committed by trusted_setup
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


def run_verified(method, vector, docs, texts, auth, args) -> None:
    from ciphersearch.packing import theoretical_counts
    dim, m = args.dim, auth.state.manifest
    print(f"\n=== {method} | d={dim} | {len(docs)} documents | authenticated records + randomized audit")
    print(f"  database commitment {m.commitment_id()} (pinned manifest digest), "
          f"{m.num_documents} records, Merkle root {m.merkle_root[:16]}...")
    r = auth.search(vector, k=args.k, method=method)
    t = r.timings
    print(f"  CKKS: server {t['server_eval_ms']:.1f} ms | round trip {t['round_trip_ms']:.1f} ms | "
          f"expected {theoretical_counts(method, m.num_documents, dim, auth.params.slots)['result_ciphertexts']} "
          f"result ciphertexts")
    if r.status == "rejected":
        print(f"  REJECTED by the {r.mechanism} check: {r.reason}.")
        print("  No ranking released. The client discarded its key and opened a new session "
              f"(re-keyed {auth.rekeys} time(s)).")
        return
    a = r.audit
    print(f"  structure check: passed | randomized audit: PASSED with {a.challenges_used} fresh secret "
          f"challenges (tolerance {a.threshold:.1e}) in {t['audit_ms']:.2f} ms")
    print(f"  ({auth.state.pools[dim].remaining()} unused challenges left; none were sent to the server)")
    records, rt = auth.fetch_records(r.indices)
    ok = sum(x.ok for x in records)
    print(f"  records: {ok}/{len(records)} verified against the pinned Merkle root in "
          f"{rt.get('records_verify_ms', float('nan')):.2f} ms; fetched in {rt.get('records_fetch_ms', float('nan')):.1f} ms "
          f"({rt.get('records_bytes', 0) / 1024:.0f} KB)")
    print(f"  privacy cost: fetching records told the server these {len(records)} document indices")
    total = (t["encrypt_ms"] + t["round_trip_ms"] + t["structure_and_decrypt_ms"] + t["audit_ms"]
             + t["topk_ms"] + rt.get("records_fetch_ms", 0) + rt.get("records_verify_ms", 0))
    print(f"  overhead: audit {t['audit_ms']:.2f} ms + records {rt.get('records_fetch_ms', 0) + rt.get('records_verify_ms', 0):.1f} ms"
          f" | total query latency {total:.1f} ms")
    for rank, (x, s) in enumerate(zip(records, r.scores), start=1):
        mark = "verified" if x.ok else f"NOT VERIFIED ({x.reason})"
        body = textwrap.shorten(x.text.replace("\n", " "), width=120, placeholder="...")
        print(f"  {rank}. {s:+.4f}  [{mark}] {body}")


def ensure_trusted_state(args):
    from ciphersearch.security.authenticated_search import TrustedState
    directory = ROOT / "runtime" / ("trusted-synthetic" if args.synthetic else "trusted")
    if not (directory / "pinned_digest.txt").exists() or not (directory / f"pool_d{args.dim}").exists():
        print("No trusted state yet: running trusted offline preprocessing (scripts/trusted_setup.py)...")
        cmd = [sys.executable, str(ROOT / "scripts" / "trusted_setup.py"), "--out", str(directory),
               "--dims", str(args.dim)] + (["--synthetic"] if args.synthetic else [])
        subprocess.run(cmd, check=True)
    return TrustedState.load(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", nargs="?")
    parser.add_argument("--method", choices=METHODS, default="packed")
    parser.add_argument("--compare", action="store_true", help="run plaintext, packed and diagonal")
    parser.add_argument("--dim", type=int, default=256, help="embedding dimension")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--docs", type=int, default=None, help="limit the number of documents")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="verify returned records (Merkle) and audit scores (randomized check)")
    parser.add_argument("--simulate-tampering", nargs="?", const="promote", choices=sorted(ATTACKS),
                        help="run a DISHONEST server (implies --verify)")
    parser.add_argument("--challenges", type=int, default=4, help="audit challenges per response")
    args = parser.parse_args()
    if args.simulate_tampering:
        args.verify = True
    if args.verify and args.docs is not None:
        parser.error("--verify checks the whole committed database; do not combine it with --docs")
    sys.stdout.reconfigure(line_buffering=True)  # keep client and server lines in order
    if args.method == "naive" and not args.compare and args.docs is None:
        args.docs = 500  # naive is slow and its replies are large
    methods = ["plaintext", "packed", "diagonal"] if args.compare else [args.method]

    docs, texts, embed = load_corpus(args.synthetic, args.docs)
    params = load_config(ROOT / "configs" / "default.yaml")["ckks"]
    encrypted = [m for m in methods if m != "plaintext"]
    state = ensure_trusted_state(args) if args.verify else None

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "documents.npy"
        np.save(path, docs)  # public data: the only file the server is given
        command = [sys.executable, "-m", "ciphersearch.server", "--embeddings", str(path)]
        if args.verify:  # the server also hosts records and proofs (it is not trusted for them)
            if args.synthetic:
                records = Path(tmp) / "records.json"
                records.write_text(json.dumps({"doc_ids": [str(i) for i in range(len(texts))],
                                               "doc_texts": texts}))
                command += ["--dataset", str(records), "--embedding-model", "synthetic",
                            "--embedding-revision", "none"]
            else:
                command += ["--dataset", str(ROOT / "data" / "processed" / "fiqa.json")]
        if args.simulate_tampering:
            spec, what = ATTACKS[args.simulate_tampering]
            command[2] = "ciphersearch.security.malicious_server"
            command += ["--attack", spec]
            print(f"!! DISHONEST SERVER: it {what}.")
        server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        try:
            client = None
            if encrypted:
                port = server.stdout.readline().split()[1]
                url = f"http://127.0.0.1:{port}"
                if args.verify:
                    from ciphersearch.security.authenticated_search import (AuthenticatedSearchClient,
                                                                            load_tolerances)
                    client = AuthenticatedSearchClient(url, args.dim, state, load_tolerances(
                        ROOT / "configs" / "audit.json"), encrypted, args.challenges, params)
                    keygen_ms, key_bytes = client.client.keygen_ms, client.client.evaluation_key_bytes
                else:
                    client = SearchClient(url, args.dim, encrypted, params)
                    keygen_ms, key_bytes = client.keygen_ms, client.evaluation_key_bytes
                print(f"Keys generated in {keygen_ms:.0f} ms. The secret key stays in this process; "
                      f"{key_bytes / 2**20:.1f} MB of public rotation keys uploaded once.")

            def ask(query: str) -> None:
                print("\n[client] synthetic query = document 17 plus noise, so document 17 should rank first"
                      if args.synthetic else f"\n[client] query (never leaves this process): {query!r}")
                vector = embed(query)
                for method in methods:
                    if args.verify and method != "plaintext":
                        run_verified(method, vector, docs, texts, client, args)
                    else:
                        run(method, vector, docs, texts, client, args)

            if args.query or args.synthetic:
                ask(args.query or DEFAULT_QUERY)
                if args.simulate_tampering == "replay":  # a replay needs a second, different query
                    print("\n[client] second query, to give the server something to replay against")
                    ask("Should I pay off my mortgage early?")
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
