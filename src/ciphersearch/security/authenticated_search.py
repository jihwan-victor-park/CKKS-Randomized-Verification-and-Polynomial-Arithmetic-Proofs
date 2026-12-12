"""Private search with authenticated records and a private randomized audit.

    trusted offline         manifest + Merkle root (pinned) ; secret challenges + w = r^T D
    client -> server        Enc(q) and a random request id (nothing else new)
    server -> client        encrypted scores
    client, locally         structure check -> decrypt -> audit -> rank -> verify records

Guarantees, each conditional on its own assumptions (see SECURITY.md):
  * CKKS:   the server does not learn the query (Ring-LWE, honest-but-curious for privacy).
  * Merkle: every record shown to the user belongs to the pinned snapshot (SHA-256).
  * Audit:  a wrong score vector is rejected with the probability bounded in
            report/soundness_analysis.md (secret fresh challenges, error model).
Not guaranteed: that the server searched correctly when the error is below the tolerance;
public verifiability; privacy of WHICH records are fetched afterwards (see `fetch_records`).

Reaction attacks: whether the client rejects is a bit that depends on decrypted values,
and CKKS is not secure against chosen ciphertexts. After any rejection this client
discards its key and opens a new session, so each secret key is exposed to at most one
rejection. That bounds, but does not remove, what the server can learn from reactions.
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import protocol
from ..client import SearchClient
from ..commitments import DatabaseManifest, DocumentRecord, MembershipProof, load_pinned, verify_record
from ..config import CkksParams
from ..packing import theoretical_counts
from ..plaintext import normalize_embeddings, top_k
from ..verification import (AuditBinding, AuditResult, Auditor, ChallengePool, ToleranceModel,
                            prepare_audit_challenges)


# --- trusted offline preprocessing ---------------------------------------------------------

def trusted_setup(directory: Path, manifest: DatabaseManifest, committed_embeddings: np.ndarray,
                  dimensions, challenges_per_dimension: int) -> dict:
    """Write the pinned manifest and one secret challenge pool per dimension.

    Run where the TRUE database is available. Returns timings for the report.
    """
    from ..commitments import derive_dimension
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(manifest.to_json())
    (directory / "pinned_digest.txt").write_text(manifest.digest().hex() + "\n")
    timings = {}
    for d in dimensions:
        t0 = time.perf_counter()
        D = derive_dimension(committed_embeddings, d)
        binding = AuditBinding(manifest.digest().hex(), d, manifest.num_documents)
        pool = prepare_audit_challenges(D, challenges_per_dimension, binding)
        pool.save(directory / f"pool_d{d}")
        timings[d] = time.perf_counter() - t0
    return timings


@dataclass
class TrustedState:
    manifest: DatabaseManifest
    pools: dict[int, ChallengePool]

    @classmethod
    def load(cls, directory: Path) -> "TrustedState":
        directory = Path(directory)
        manifest = load_pinned((directory / "manifest.json").read_text(),
                               (directory / "pinned_digest.txt").read_text().strip())
        pools = {int(p.name.removeprefix("pool_d")): ChallengePool.load(p)
                 for p in sorted(directory.glob("pool_d*"))}
        return cls(manifest, pools)


def load_tolerances(path: Path) -> dict[str, ToleranceModel]:
    """configs/audit.json: per-method calibrated error level and delta."""
    cfg = json.loads(Path(path).read_text())
    return {m: ToleranceModel(v["error_rms"], cfg["delta"]) for m, v in cfg["methods"].items()}


# --- client --------------------------------------------------------------------------------

@dataclass
class VerifiedRecord:
    index: int
    doc_id: str
    text: str
    ok: bool
    reason: str


@dataclass
class AuthenticatedResult:
    status: str                    # "accepted" or "rejected"
    mechanism: str                 # which check decided: structure / audit / ok
    reason: str
    indices: np.ndarray | None = None
    scores: np.ndarray | None = None
    audit: AuditResult | None = None
    timings: dict = field(default_factory=dict)
    records: list[VerifiedRecord] = field(default_factory=list)


class AuthenticatedSearchClient:
    def __init__(self, url: str, dimension: int, state: TrustedState,
                 tolerances: dict[str, ToleranceModel], methods=("packed",),
                 challenges_per_response: int = 4, params: CkksParams = CkksParams()) -> None:
        if dimension not in state.manifest.supported_dimensions:
            raise ValueError("dimension not covered by the trusted manifest")
        self.url, self.dimension, self.state, self.params = url, dimension, state, params
        self.methods, self.tolerances, self.k = tuple(methods), tolerances, challenges_per_response
        self.binding = AuditBinding(state.manifest.digest().hex(), dimension,
                                    state.manifest.num_documents)
        self.rekeys = 0
        self._connect()

    def _connect(self) -> None:
        self.client = SearchClient(self.url, self.dimension, self.methods, self.params)
        if self.client.num_docs != self.state.manifest.num_documents:
            raise ValueError("server's database size differs from the trusted manifest")

    def search(self, embedding: np.ndarray, k: int = 10, method: str = "packed") -> AuthenticatedResult:
        clock = time.perf_counter_ns
        t = {}
        query = normalize_embeddings(np.asarray(embedding)[: self.dimension])
        request_id = secrets.token_hex(8)
        meta, blobs, sent = self.client.request(query, method, request_id)
        t.update(encrypt_ms=sent["encrypt_ms"], round_trip_ms=sent["round_trip_ms"],
                 server_eval_ms=float(meta.get("eval_ms", float("nan"))),
                 query_bytes=sent["query_bytes"], result_bytes=sum(map(len, blobs)))
        if "server_cpu_ms" in meta:  # reported by the v3 provider; v2 servers omit it
            t["server_cpu_ms"] = float(meta["server_cpu_ms"])

        t0 = clock()
        problem = self._structure_problem(meta, blobs, method, request_id)
        scores = None
        if problem is None:
            try:
                scores = self.client.decrypt_scores(blobs, method)
            except Exception as e:  # noqa: BLE001 - any malformed ciphertext is a rejection
                problem = f"could not decode the response: {type(e).__name__}"
        t1 = clock()
        t["structure_and_decrypt_ms"] = (t1 - t0) / 1e6
        if problem is not None:
            return self._reject("structure", problem, None, t)

        auditor = Auditor(self.state.pools[self.dimension], self.tolerances[method], self.binding, self.k)
        audit = auditor.audit(query, scores)
        t2 = clock()
        t["audit_ms"] = (t2 - t1) / 1e6
        if not audit.accepted:
            return self._reject("structure" if audit.reason.startswith("malformed") else "audit",
                                audit.reason, audit, t)
        ids, top_scores = top_k(scores, k)
        t["topk_ms"] = (clock() - t2) / 1e6
        return AuthenticatedResult("accepted", "ok", "structure and audit passed", ids, top_scores,
                                   audit, t)

    def _structure_problem(self, meta, blobs, method, request_id) -> str | None:
        # Request ids catch mix-ups (bugs, misrouted replies). A malicious server can echo any
        # id, so this is NOT a cryptographic binding; the audit is what catches replays.
        if meta.get("request_id") != request_id:
            return "reply does not carry this request's id"
        expected = theoretical_counts(method, self.state.manifest.num_documents, self.dimension,
                                      self.params.slots)["result_ciphertexts"]
        if len(blobs) != expected:
            return f"expected {expected} result ciphertexts, got {len(blobs)}"
        return None

    def _reject(self, mechanism, reason, audit, timings) -> AuthenticatedResult:
        # No ranking is released. Fresh key and session before the next query (see module doc).
        self.rekeys += 1
        self._connect()
        return AuthenticatedResult("rejected", mechanism, reason, audit=audit, timings=timings)

    def fetch_records(self, indices) -> tuple[list[VerifiedRecord], dict]:
        """Fetch and verify records. PRIVACY COST: the server learns these indices."""
        t0 = time.perf_counter_ns()
        meta, blobs = protocol.post(f"{self.url}/records", {"indices": [int(i) for i in indices]})
        t1 = time.perf_counter_ns()
        out = []
        if len(meta.get("records", [])) != len(indices) or len(blobs) != len(indices):
            return [VerifiedRecord(int(i), "?", "", False, "wrong number of records") for i in indices], {}
        for i, rec, proof, blob in zip(indices, meta["records"], meta["proofs"], blobs):
            try:
                record, proof = DocumentRecord.from_dict(rec), MembershipProof.from_dict(proof)
                text = blob.decode("utf-8")
                ok, reason = verify_record(self.state.manifest, int(i), record, proof, text)
            except (KeyError, ValueError) as e:
                record, text, ok, reason = None, "", False, f"malformed record: {e}"
            out.append(VerifiedRecord(int(i), record.doc_id if record else "?", text, ok, reason))
        t2 = time.perf_counter_ns()
        return out, {"records_fetch_ms": (t1 - t0) / 1e6, "records_verify_ms": (t2 - t1) / 1e6,
                     "records_bytes": len(protocol.pack(meta, blobs))}
