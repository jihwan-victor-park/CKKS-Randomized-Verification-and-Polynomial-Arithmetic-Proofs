"""Client-side execution of each architecture, with measurement.

Every call returns what the comparison needs: latency, client CPU time, provider CPU time
(as reported by the provider process), bytes up and down, and correctness checks. Bytes are
counted from the actual serialized messages.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import protocol
from ..commitments import AuthenticatedDatabase, DocumentRecord, MembershipProof, verify_record
from ..embeddings import MODEL, REVISION, truncate
from ..pir import BfvParams, PirClient, decode_payload
from ..plaintext import top_k
from ..security.authenticated_search import (AuthenticatedSearchClient, TrustedState,
                                             load_tolerances, trusted_setup)


@dataclass
class Run:
    """One architecture executing one query."""

    arch: str
    ids: list[int] = field(default_factory=list)
    latency_ms: float = 0.0
    client_cpu_ms: float = 0.0
    server_cpu_ms: float = 0.0
    upload_bytes: int = 0
    download_bytes: int = 0
    records_verified: int = 0
    records_requested: int = 0
    accepted: bool = True
    detail: dict = field(default_factory=dict)


def post(url: str, meta: dict, blobs=()) -> tuple[dict, list[bytes], int, int]:
    """protocol.post that also returns the exact request and response sizes."""
    body = protocol.pack(meta, list(blobs))
    request = urllib.request.Request(url, data=body, method="POST")
    with urllib.request.urlopen(request) as response:
        raw = response.read()
    reply, out = protocol.unpack(raw)
    return reply, out, len(body), len(raw)


class QueryEmbedder:
    """Local query embedding on one thread (the provider in A also uses one thread)."""

    def __init__(self) -> None:
        from ..embeddings import Embedder
        self.model = Embedder(threads=1)

    def __call__(self, text: str) -> np.ndarray:
        return self.model.embed_queries([text])[0]


class LocalRetriever:
    """Architecture B: exact NumPy search over normalized embeddings on the device."""

    def __init__(self, embeddings: np.ndarray, texts: list[str]) -> None:
        self.embeddings, self.texts = embeddings, texts
        self._norm: dict[int, np.ndarray] = {}

    def prepare(self, d: int) -> float:
        t0 = time.perf_counter()
        self._norm[d] = truncate(self.embeddings, d)
        return (time.perf_counter() - t0) * 1e3

    def search(self, query_full: np.ndarray, k: int, d: int) -> tuple[np.ndarray, np.ndarray]:
        if d not in self._norm:
            self.prepare(d)
        return top_k(self._norm[d] @ truncate(query_full, d), k)

    def index_bytes(self, d: int) -> int:
        return self.embeddings.shape[0] * d * 8  # float64 normalized matrix


def run_local(embedder: QueryEmbedder, local: LocalRetriever, text: str, k: int, d: int,
              fetch: int) -> Run:
    c0, t0 = time.process_time(), time.perf_counter()
    q = embedder(text)
    t1 = time.perf_counter()
    ids, _ = local.search(q, k, d)
    _ = [local.texts[i] for i in ids[:fetch]]
    t2 = time.perf_counter()
    return Run("B_local", [int(i) for i in ids], (t2 - t0) * 1e3, (time.process_time() - c0) * 1e3,
               detail={"embed_ms": (t1 - t0) * 1e3, "search_ms": (t2 - t1) * 1e3})


class ProviderClient:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self._pir: PirClient | None = None
        self._pir_session = None

    # -- A ---------------------------------------------------------------------------------
    def plain_search(self, text: str, k: int, d: int, fetch: int, manifest=None) -> Run:
        c0, t0 = time.process_time(), time.perf_counter()
        reply, blobs, up, down = post(f"{self.url}/plain_search",
                                      {"query": text, "k": k, "dimension": d, "fetch": fetch})
        verified = 0
        if manifest is not None:
            for i, rec, proof, blob in zip(reply["ids"], reply["records"], reply["proofs"], blobs):
                ok, _ = verify_record(manifest, int(i), DocumentRecord.from_dict(rec),
                                      MembershipProof.from_dict(proof), blob.decode("utf-8"))
                verified += ok
        t1 = time.perf_counter()
        return Run("A_conventional", reply["ids"], (t1 - t0) * 1e3, (time.process_time() - c0) * 1e3,
                   reply["server_cpu_ms"], up, down, verified, len(blobs),
                   detail={"server_embed_ms": reply["embed_ms"], "server_search_ms": reply["search_ms"]})

    # -- C ---------------------------------------------------------------------------------
    def ckks_client(self, state: TrustedState, tolerances, d: int, method: str,
                    challenges: int = 4) -> AuthenticatedSearchClient:
        return AuthenticatedSearchClient(self.url, d, state, tolerances, (method,), challenges)

    def run_ckks(self, client: AuthenticatedSearchClient, embedder: QueryEmbedder, text: str,
                 k: int, method: str, fetch: int, pir: bool = False) -> Run:
        c0, t0 = time.process_time(), time.perf_counter()
        q = embedder(text)
        t1 = time.perf_counter()
        result = client.search(q, k, method)
        t2 = time.perf_counter()
        tm = result.timings
        server_cpu = tm.get("server_cpu_ms", tm.get("server_eval_ms", 0.0))
        run = Run("D_ckks_pir" if pir else "C_ckks", [], 0.0, 0.0, server_cpu,
                  tm.get("query_bytes", 0), tm.get("result_bytes", 0), accepted=result.status == "accepted",
                  detail={"embed_ms": (t1 - t0) * 1e3, "search_ms": (t2 - t1) * 1e3,
                          "server_eval_ms": tm.get("server_eval_ms"), "audit_ms": tm.get("audit_ms"),
                          "decrypt_ms": tm.get("structure_and_decrypt_ms"), "mechanism": result.mechanism})
        if result.status != "accepted":
            run.latency_ms = (time.perf_counter() - t0) * 1e3
            run.client_cpu_ms = (time.process_time() - c0) * 1e3
            return run
        run.ids = [int(i) for i in result.indices]
        targets = run.ids[:fetch]
        run.records_requested = len(targets)
        if pir:
            for i in targets:
                r = self.pir_fetch(i, client.state.manifest)
                run.records_verified += r["ok"]
                run.upload_bytes += r["upload_bytes"]
                run.download_bytes += r["download_bytes"]
                run.server_cpu_ms += r["server_cpu_ms"]
            run.detail["pir_ms"] = (time.perf_counter() - t2) * 1e3
        else:
            meta, blobs, up, down = post(f"{self.url}/records", {"indices": targets})
            for i, rec, proof, blob in zip(targets, meta["records"], meta["proofs"], blobs):
                ok, _ = verify_record(client.state.manifest, i, DocumentRecord.from_dict(rec),
                                      MembershipProof.from_dict(proof), blob.decode("utf-8"))
                run.records_verified += ok
            run.upload_bytes += up
            run.download_bytes += down
            run.server_cpu_ms += meta.get("server_cpu_ms", 0.0)
            run.detail["fetch_ms"] = (time.perf_counter() - t2) * 1e3
        run.latency_ms = (time.perf_counter() - t0) * 1e3
        run.client_cpu_ms = (time.process_time() - c0) * 1e3
        return run

    # -- D ---------------------------------------------------------------------------------
    def open_pir(self) -> dict:
        """One-time: fetch the public layout, create keys, upload rotation keys."""
        c0, t0 = time.process_time(), time.perf_counter()
        layout, _, up0, down0 = post(f"{self.url}/pir_layout", {})
        params = BfvParams.from_dict(layout["params"])
        self._pir = PirClient(layout["num_records"], layout["slots_per_record"],
                              layout["records_per_column"], params)
        keys = self._pir.galois_keys_bytes()
        reply, _, up1, down1 = post(f"{self.url}/pir_session", {}, [keys])
        self._pir_session = reply["session"]
        return {"setup_ms": (time.perf_counter() - t0) * 1e3,
                "client_cpu_ms": (time.process_time() - c0) * 1e3,
                "galois_key_bytes": len(keys), "upload_bytes": up0 + up1,
                "download_bytes": down0 + down1, "layout": layout}

    def pir_fetch(self, index: int, manifest) -> dict:
        if self._pir is None:
            self.open_pir()
        c0, t0 = time.process_time(), time.perf_counter()
        query = self._pir.query(index)
        t1 = time.perf_counter()
        reply, answer, up, down = post(f"{self.url}/pir", {"session": self._pir_session}, query)
        t2 = time.perf_counter()
        try:
            record, text, proof = decode_payload(self._pir.decode(answer, index))
            ok, reason = verify_record(manifest, index, record, proof, text)
        except ValueError as e:
            ok, reason, text = False, f"undecodable: {e}", ""
        t3 = time.perf_counter()
        return {"ok": ok, "reason": reason, "text": text, "upload_bytes": up, "download_bytes": down,
                "server_cpu_ms": reply["server_cpu_ms"], "server_ms": reply["server_ms"],
                "query_ms": (t1 - t0) * 1e3, "round_trip_ms": (t2 - t1) * 1e3,
                "decode_verify_ms": (t3 - t2) * 1e3, "latency_ms": (t3 - t0) * 1e3,
                "client_cpu_ms": (time.process_time() - c0) * 1e3,
                "noise_budget": list(self._pir.last_noise_budget)}

    # -- B on a remote corpus: one-time full download ------------------------------------
    def bulk_download(self, manifest) -> tuple[LocalRetriever, dict]:
        c0, t0 = time.process_time(), time.perf_counter()
        meta, blobs, up, down = post(f"{self.url}/bulk", {})
        t1 = time.perf_counter()
        emb = np.frombuffer(blobs[0], dtype="<f4").reshape(meta["num_documents"], -1).copy()
        body = json.loads(blobs[1])
        db = AuthenticatedDatabase.build(body["doc_ids"], body["doc_texts"], emb,
                                         manifest.database_version, MODEL, REVISION)
        if db.tree.root != manifest.root:
            raise ValueError("downloaded corpus does not match the pinned Merkle root")
        t2 = time.perf_counter()
        return LocalRetriever(emb, body["doc_texts"]), {
            "download_ms": (t1 - t0) * 1e3, "verify_ms": (t2 - t1) * 1e3, "upload_bytes": up,
            "download_bytes": down, "client_cpu_ms": (time.process_time() - c0) * 1e3}

    def observations(self) -> list[dict]:
        return post(f"{self.url}/observations", {})[0]["observations"]


def build_trusted_state(directory: Path, doc_ids, texts, embeddings, database_version: str,
                        dataset: str, dims=(256,), challenges: int = 400) -> tuple[TrustedState, dict]:
    """Trusted offline preprocessing for one corpus (manifest + secret audit challenges)."""
    t0 = time.perf_counter()
    db = AuthenticatedDatabase.build(doc_ids, texts, embeddings, database_version, MODEL, REVISION)
    manifest = db.manifest(dataset, database_version, (768, 512, 256, 128, 64))
    t1 = time.perf_counter()
    timings = trusted_setup(Path(directory), manifest, embeddings, dims, challenges)
    return TrustedState.load(directory), {"commit_ms": (t1 - t0) * 1e3,
                                          "challenge_s": timings, "challenges": challenges}


def default_tolerances(root: Path):
    return load_tolerances(Path(root) / "configs" / "audit.json")
