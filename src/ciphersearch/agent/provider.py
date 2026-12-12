"""EMULATED remote retrieval provider: one local process standing in for a remote service.

It is not a model of any real company's deployment. It offers, over one corpus:

    /plain_search   Architecture A: receives the task TEXT, embeds it, searches in plaintext
    /session,/search Architectures C/D: CKKS encrypted search (inherited from v1/v2 server)
    /records        fetch records + Merkle proofs by index (reveals the indices)
    /pir_session    upload BFV rotation keys for PIR
    /pir            Architecture D: PIR fetch of one padded, authenticated record
    /bulk           Architecture B on a remote corpus: download the whole public corpus once
    /observations   what this provider could read so far (for the exposure audit)

Every handler records, in `observations`, the plaintext items it could read from the request
(text, indices) and the sizes of ciphertexts it could not. The audit then searches these logs
for anything the client meant to keep private.

Run: python -m ciphersearch.agent.provider --dataset F.json --embeddings F.npy [--pir] [--port 0]
"""

from __future__ import annotations

import argparse
import json
import secrets
import time

import numpy as np

from ..commitments import AuthenticatedDatabase
from ..embeddings import MODEL, REVISION, truncate
from ..pir import BfvParams, PirDatabase, PirServer, encode_payload
from ..plaintext import top_k
from ..server import SearchServer, log, make_handler

MAX_PIR_SESSIONS = 8


class ProviderServer(SearchServer):
    def __init__(self, embeddings, database, texts, doc_ids, pir: bool = False,
                 pir_record_bytes: int | None = None) -> None:
        super().__init__(embeddings, database, texts)
        self.doc_ids = doc_ids
        self.observations: list[dict] = []
        self._embedder = None
        self._normalized: dict[int, np.ndarray] = {}
        self.pir = None
        self.pir_sessions: dict[str, object] = {}
        if pir:
            t0 = time.perf_counter()
            payloads = [encode_payload(*database.prove(i)[:1], texts[i], database.prove(i)[1])
                        for i in range(len(texts))]
            params = BfvParams()
            pdb = PirDatabase(payloads, params.bytes_per_slot, params.row_slots, pir_record_bytes)
            self.pir = PirServer(pdb, params)
            pre = self.pir.precompute()
            self.pir_setup = {"payload_bytes": sum(map(len, payloads)), "record_bytes": pdb.record_bytes,
                              "records_per_column": pdb.records_per_column, "columns": pdb.num_columns,
                              "stored_plaintext_bytes": self.pir.stored_plaintext_bytes(),
                              "precompute_s": pre, "total_setup_s": time.perf_counter() - t0}
            log(f"PIR database: {pdb.num_records} records, {pdb.record_bytes} B each, "
                f"{pdb.records_per_column}/column, {self.pir.stored_plaintext_bytes() / 1e6:.0f} MB "
                f"of plaintexts, precomputed in {pre:.1f} s")

    def observe(self, endpoint: str, **seen) -> None:
        self.observations.append({"endpoint": endpoint, "time": time.time(), **seen})

    # -- inherited routes, with observation logging ----------------------------------------
    def open_session(self, meta, blobs):
        self.observe("/session", key_bytes=len(blobs[0]), dimension=meta.get("dimension"))
        return super().open_session(meta, blobs)

    def search(self, meta, blobs):
        c0 = time.process_time()
        reply, payload = super().search(meta, blobs)
        reply["server_cpu_ms"] = (time.process_time() - c0) * 1e3
        self.observe("/search", ciphertext_bytes=len(blobs[0]), method=meta.get("method"))
        return reply, payload

    def records(self, meta, blobs):
        c0 = time.process_time()
        reply, payload = super().records(meta, blobs)
        reply["server_cpu_ms"] = (time.process_time() - c0) * 1e3
        self.observe("/records", indices=[int(i) for i in meta["indices"]])
        return reply, payload

    # -- Architecture A --------------------------------------------------------------------
    def plain_search(self, meta, blobs):
        c0, t0 = time.process_time(), time.perf_counter()
        text, k, d = str(meta["query"]), int(meta.get("k", 10)), int(meta.get("dimension", 768))
        if self._embedder is None:
            from ..embeddings import Embedder
            self._embedder = Embedder(threads=1)
        t1 = time.perf_counter()
        q = truncate(self._embedder.embed_queries([text])[0], d)
        t2 = time.perf_counter()
        if d not in self._normalized:
            self._normalized[d] = truncate(self.embeddings, d)
        ids, scores = top_k(self._normalized[d] @ q, k)
        t3 = time.perf_counter()
        fetch = int(meta.get("fetch", k))
        recs = [self.database.prove(int(i)) for i in ids[:fetch]] if self.database else []
        self.observe("/plain_search", query_text=text, result_ids=[int(i) for i in ids],
                     scores=[float(s) for s in scores])
        reply = {"ids": [int(i) for i in ids], "scores": [float(s) for s in scores],
                 "records": [r.to_dict() for r, _ in recs], "proofs": [p.to_dict() for _, p in recs],
                 "embed_ms": (t2 - t1) * 1e3, "search_ms": (t3 - t2) * 1e3,
                 "server_ms": (time.perf_counter() - t0) * 1e3,
                 "server_cpu_ms": (time.process_time() - c0) * 1e3}
        return reply, [self.texts[int(i)].encode("utf-8") for i in ids[:fetch]]

    # -- Architecture D --------------------------------------------------------------------
    def pir_session(self, meta, blobs):
        if self.pir is None:
            raise ValueError("this provider has no PIR database")
        import tenseal.sealapi as seal

        from ..ckks_backend import from_bytes
        keys = from_bytes(seal.GaloisKeys, self.pir.context, blobs[0])
        if len(self.pir_sessions) >= MAX_PIR_SESSIONS:
            self.pir_sessions.pop(next(iter(self.pir_sessions)))
        session = secrets.token_hex(8)
        self.pir_sessions[session] = keys
        self.observe("/pir_session", key_bytes=len(blobs[0]))
        db = self.pir.db
        return {"session": session, "num_records": db.num_records,
                "slots_per_record": db.slots_per_record,
                "records_per_column": db.records_per_column,
                "params": self.pir.params.to_dict()}, []

    def pir_layout(self, meta, blobs):
        """Public layout so a client can prepare rotation keys before opening a session."""
        if self.pir is None:
            raise ValueError("this provider has no PIR database")
        db = self.pir.db
        return {"num_records": db.num_records, "slots_per_record": db.slots_per_record,
                "records_per_column": db.records_per_column, "params": self.pir.params.to_dict(),
                "setup": self.pir_setup}, []

    def pir_query(self, meta, blobs):
        self.pir.galois_keys = self.pir_sessions[meta["session"]]
        c0, t0 = time.process_time(), time.perf_counter()
        answer = self.pir.answer(blobs)
        self.observe("/pir", ciphertext_bytes=sum(map(len, blobs)))
        return {"server_ms": (time.perf_counter() - t0) * 1e3,
                "server_cpu_ms": (time.process_time() - c0) * 1e3,
                "ops": self.pir.stats.to_dict()}, answer

    # -- Architecture B on a remote corpus ---------------------------------------------------
    def bulk(self, meta, blobs):
        self.observe("/bulk")
        body = json.dumps({"doc_ids": self.doc_ids, "doc_texts": self.texts}).encode()
        return {"num_documents": len(self.texts)}, [np.ascontiguousarray(self.embeddings, "<f4").tobytes(), body]

    def get_observations(self, meta, blobs):
        return {"observations": self.observations}, []


def provider_handler(app: ProviderServer):
    base = make_handler(app)

    class Handler(base):
        def do_POST(self):
            extra = {"/plain_search": app.plain_search, "/pir_session": app.pir_session,
                     "/pir_layout": app.pir_layout, "/pir": app.pir_query, "/bulk": app.bulk,
                     "/observations": app.get_observations}
            if self.path in extra:
                from .. import protocol
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    body = protocol.pack(*extra[self.path](*protocol.unpack(self.rfile.read(length))))
                    self.send_response(200)
                except Exception as e:  # noqa: BLE001
                    log(f"request failed: {type(e).__name__}: {e}")
                    body = f"{type(e).__name__}: {e}".encode()
                    self.send_response(400)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_POST()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="emulated remote retrieval provider")
    parser.add_argument("--dataset", required=True, help="JSON with doc_ids and doc_texts")
    parser.add_argument("--embeddings", required=True, help=".npy float32 (M, 768)")
    parser.add_argument("--database-version", required=True)
    parser.add_argument("--pir", action="store_true")
    parser.add_argument("--pir-record-bytes", type=int, default=None)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    data = json.loads(open(args.dataset).read())
    emb = np.load(args.embeddings)
    db = AuthenticatedDatabase.build(data["doc_ids"], data["doc_texts"], emb, args.database_version,
                                     MODEL, REVISION)
    app = ProviderServer(emb, db, data["doc_texts"], data["doc_ids"], args.pir, args.pir_record_bytes)
    log(f"provider ready: {len(emb)} documents, Merkle root {db.tree.root.hex()[:16]}...")
    from http.server import HTTPServer
    server = HTTPServer(("127.0.0.1", args.port), provider_handler(app))
    print(f"READY {server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
