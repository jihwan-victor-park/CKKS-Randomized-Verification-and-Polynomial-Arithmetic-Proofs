"""SERVER side: an untrusted evaluator that runs as its own process.

It holds public document embeddings and receives parameters, rotation keys and an
encrypted query. It imports nothing that could decrypt. Its log shows everything it is
able to observe: ciphertext sizes and operation counts.

Optionally (--dataset) it also hosts the document records and their Merkle proofs. It is
NOT trusted for these: the client checks every record against a manifest it pinned
beforehand. Fetching records reveals WHICH documents the client asked for.

Run:  python -m ciphersearch.server --embeddings FILE.npy [--dataset FILE.json] [--port 8441]
"""

from __future__ import annotations

import argparse
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from . import protocol
from .ckks_backend import Evaluation, OpStats, to_bytes
from .config import CkksParams
from .methods import METHODS
from .plaintext import normalize_embeddings

MAX_SESSIONS = 8
MAX_RECORDS_PER_REQUEST = 100


def log(message: str) -> None:
    print(f"[server] {message}", file=sys.stderr, flush=True)


class SearchServer:
    def __init__(self, embeddings: np.ndarray, database=None, texts=None) -> None:
        self.embeddings = embeddings
        self.database, self.texts = database, texts  # AuthenticatedDatabase, list[str]
        self.sessions: dict[str, Evaluation] = {}
        self.indexes: dict[tuple, object] = {}  # encoded documents, shared by all sessions

    def open_session(self, meta: dict, blobs: list[bytes]) -> tuple[dict, list[bytes]]:
        ev = Evaluation(CkksParams.from_dict(meta["ckks"]))
        ev.load_galois_keys(blobs[0])
        if len(self.sessions) >= MAX_SESSIONS:
            self.sessions.pop(next(iter(self.sessions)))
        session = secrets.token_hex(8)
        self.sessions[session] = ev
        log(f"session opened: N={ev.params.ring_dimension}, rotation keys {len(blobs[0]):,} bytes")
        for method in meta.get("methods", []):  # do the offline encoding now, not on query 1
            self.index_for(ev.params, method, int(meta["dimension"]))
        return {"session": session, "num_docs": len(self.embeddings)}, []

    def index_for(self, params: CkksParams, method: str, dim: int):
        key = (params, method, dim)
        if key not in self.indexes:
            documents = normalize_embeddings(self.embeddings[:, :dim])
            # The index gets its own key-less Evaluation for encoding documents.
            index = METHODS[method].index(Evaluation(params), documents)
            index.precompute()
            self.indexes[key] = index
            log(f"encoded {len(documents)} public documents for {method} d={dim} (offline step)")
        return self.indexes[key]

    def search(self, meta: dict, blobs: list[bytes]) -> tuple[dict, list[bytes]]:
        ev, method, dim = self.sessions[meta["session"]], meta["method"], int(meta["dimension"])
        index = self.index_for(ev.params, method, dim)
        query = ev.load_ciphertext(blobs[0])
        ev.stats = OpStats()
        index.ev = ev  # evaluate under this client's rotation keys
        t0 = time.perf_counter_ns()
        results = list(index.evaluate(query))
        eval_ms = (time.perf_counter_ns() - t0) / 1e6
        payload = [to_bytes(ct) for ct in results]
        ops = ev.stats.to_dict()
        log(f"encrypted query {len(blobs[0]):,} bytes | {method} d={dim} | "
            f"{index.num_batches} batches | ops {ops['count']} | {eval_ms:.1f} ms | "
            f"returned {len(payload)} ciphertexts, {sum(map(len, payload)):,} bytes")
        reply = {"eval_ms": eval_ms, "ops": ops, "num_batches": index.num_batches}
        if "request_id" in meta:  # echoed so the client can match replies to requests
            reply["request_id"] = str(meta["request_id"])
        return reply, payload

    def records(self, meta: dict, blobs: list[bytes]) -> tuple[dict, list[bytes]]:
        """Records, Merkle proofs and texts for the requested indices."""
        if self.database is None:
            raise ValueError("this server hosts no document records")
        indices = [int(i) for i in meta["indices"]]
        if len(indices) > MAX_RECORDS_PER_REQUEST:
            raise ValueError("too many records requested")
        records, proofs = zip(*(self.database.prove(i) for i in indices))
        log(f"records requested for {len(indices)} documents: {indices}")
        return ({"records": [r.to_dict() for r in records], "proofs": [p.to_dict() for p in proofs]},
                [self.texts[i].encode("utf-8") for i in indices])


def make_handler(app: SearchServer):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            route = {"/session": app.open_session, "/search": app.search,
                     "/records": app.records}.get(self.path)
            try:
                if route is None:
                    raise ValueError("unknown endpoint")
                length = int(self.headers.get("Content-Length", 0))
                if length > protocol.MAX_MESSAGE:
                    raise ValueError("message too large")
                body = protocol.pack(*route(*protocol.unpack(self.rfile.read(length))))
                self.send_response(200)
            except Exception as e:  # noqa: BLE001 - report to the peer, keep serving
                log(f"request failed: {type(e).__name__}")
                body = f"{type(e).__name__}: {e}".encode()
                self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence default access log; we log explicitly
            pass

    return Handler


def build_server(args, cls=SearchServer):
    embeddings = np.load(args.embeddings)
    if not args.dataset:
        return cls(embeddings)
    import json

    from .commitments import AuthenticatedDatabase
    with open(args.dataset) as f:
        data = json.load(f)
    database = AuthenticatedDatabase.build(data["doc_ids"], data["doc_texts"], embeddings,
                                           args.database_version, args.embedding_model,
                                           args.embedding_revision)
    log(f"hosting {len(data['doc_ids'])} records, Merkle root {database.tree.root.hex()[:16]}...")
    return cls(embeddings, database, data["doc_texts"])


def arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--embeddings", required=True, help=".npy matrix of PUBLIC document embeddings")
    parser.add_argument("--dataset", help="JSON with doc_ids and doc_texts, to serve records and proofs")
    from .embeddings import MODEL, REVISION
    parser.add_argument("--database-version", default="fiqa-5000-v1")
    parser.add_argument("--embedding-model", default=MODEL)
    parser.add_argument("--embedding-revision", default=REVISION)
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    return parser


def serve(app: SearchServer, port: int) -> None:
    server = HTTPServer(("127.0.0.1", port), make_handler(app))
    print(f"READY {server.server_address[1]}", flush=True)  # parsed by callers
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main() -> None:
    args = arguments(__doc__.splitlines()[0]).parse_args()
    serve(build_server(args), args.port)


if __name__ == "__main__":
    main()
