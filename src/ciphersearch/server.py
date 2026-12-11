"""SERVER side: an untrusted evaluator that runs as its own process.

It holds public document embeddings and receives parameters, rotation keys and an
encrypted query. It imports nothing that could decrypt. Its log shows everything it is
able to observe: ciphertext sizes and operation counts.

Run:  python -m ciphersearch.server --embeddings FILE.npy [--port 8441]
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


def log(message: str) -> None:
    print(f"[server] {message}", file=sys.stderr, flush=True)


class SearchServer:
    def __init__(self, embeddings: np.ndarray) -> None:
        self.embeddings = embeddings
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
        return {"eval_ms": eval_ms, "ops": ops, "num_batches": index.num_batches}, payload


def make_handler(app: SearchServer):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            route = {"/session": app.open_session, "/search": app.search}.get(self.path)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embeddings", required=True, help=".npy matrix of PUBLIC document embeddings")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    args = parser.parse_args()
    server = HTTPServer(("127.0.0.1", args.port), make_handler(SearchServer(np.load(args.embeddings))))
    print(f"READY {server.server_address[1]}", flush=True)  # parsed by callers
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
