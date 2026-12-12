"""E7: what it costs to encrypt the DOCUMENT embeddings too (single-key, exploratory).

v1/v2 protect the query; the provider holds document embeddings in plaintext. For the user's
own mail or notes stored at an untrusted provider, the documents would have to be encrypted
as well. This experiment measures that, with ONE key owned by ONE user:

    ct x pt   (v1)  scores = sum_h rot(q) * plaintext diagonal            no relinearization
    ct x ct   (E7)  scores = sum_h rot(q) * ENCRYPTED diagonal + relinearize (lazily, once
                    per giant step, on the size-3 sum) + rescale

Same CKKS parameters (N=8192, [60,40,40,60], 2^40), same Halevi-Shoup baby/giant-step
structure, same documents and queries. The user encrypts its own diagonals and uploads them
once; only that user can decrypt the scores. This is NOT a multi-user private database: no
one else can query, and the provider still sees access timing and query count. Encrypting
document TEXT and managing keys are separate requirements not addressed here.

    python experiments/encrypted_database/ct_ct_search.py [--sizes 1000 10000] [--queries 5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

import numpy as np  # noqa: E402
import tenseal.sealapi as seal  # noqa: E402

from v3_common import corpus_at, write_csv  # noqa: E402
from ciphersearch.ckks_backend import Evaluation, OpStats, to_bytes  # noqa: E402
from ciphersearch.client import ClientCrypto  # noqa: E402
from ciphersearch.config import CkksParams  # noqa: E402
from ciphersearch.diagonal_search import DiagonalIndex, diagonal_steps  # noqa: E402
from ciphersearch.embeddings import truncate  # noqa: E402
from ciphersearch.packing import pack_diagonal  # noqa: E402

D = 256


class EncryptedDiagonalIndex(DiagonalIndex):
    """Diagonal search where every diagonal is a ciphertext under the user's key."""

    def __init__(self, ev: Evaluation, documents: np.ndarray, crypto: ClientCrypto, relin_keys) -> None:
        super().__init__(ev, documents)
        self.crypto, self.relin_keys = crypto, relin_keys
        self.upload_bytes = 0

    def precompute(self) -> None:
        """Client side, one time: encrypt every rolled diagonal (seeded, as it would be sent)."""
        for g in range(self.num_batches):
            docs = self.documents[g * self.ev.slots : (g + 1) * self.ev.slots]
            for k in range(self.padded_dimension):
                diagonal = pack_diagonal(docs, k, self.ev.slots)
                if not diagonal.any():
                    self._cache[g, k] = None
                    continue
                rolled = np.roll(diagonal, (k // self.n1) * self.n1)
                self.upload_bytes += len(self.crypto.encrypt_bytes(rolled))  # what the upload costs
                self._cache[g, k] = self.crypto.encrypt(rolled)

    def evaluate(self, query_ct):
        ev = self.ev
        baby = [query_ct]
        for _ in range(self.n1 - 1):
            baby.append(ev.rotate(baby[-1], 1))
        for group in range(self.num_batches):
            acc = None
            for g in reversed(range(self.n2)):
                inner = None
                for h in range(self.n1):
                    ct = self._cache.get((group, g * self.n1 + h))
                    if ct is None:
                        continue
                    term = seal.Ciphertext()
                    ev.stats.timed("multiply", ev.evaluator.multiply, baby[h], ct, term)
                    if inner is None:
                        inner = term
                    else:
                        ev.add_inplace(inner, term)  # size-3 additions are cheap
                if inner is not None:
                    ev.stats.timed("relinearize", ev.evaluator.relinearize_inplace, inner, self.relin_keys)
                    ev.rescale(inner)
                if acc is not None:
                    acc = ev.rotate(acc, self.n1)
                    if inner is not None:
                        ev.add_inplace(acc, inner)
                else:
                    acc = inner
            ev.shrink(acc)
            yield acc


def stored_bytes(index) -> int:
    """In-memory size of the server's per-group objects (plaintexts or ciphertexts)."""
    total = 0
    for v in index._cache.values():
        if v is None:
            continue
        if isinstance(v, seal.Ciphertext):
            total += v.size() * v.coeff_modulus_size() * v.poly_modulus_degree() * 8
        else:
            total += v.coeff_count() * 8
    return total


def run(size: int, queries: int, params: CkksParams) -> list[dict]:
    c = corpus_at("email", size)
    docs = truncate(c["embeddings"], D)
    crypto = ClientCrypto(params)
    galois = crypto.galois_keys(diagonal_steps(D, params.slots))
    t0 = time.perf_counter()
    relin = crypto.relin_keys()
    relin_ms = (time.perf_counter() - t0) * 1e3
    relin_bytes = len(crypto.relin_keys_bytes())
    rows = []
    for mode in ("ct_x_pt", "ct_x_ct"):
        ev = Evaluation(params, galois)
        index = DiagonalIndex(ev, docs) if mode == "ct_x_pt" else EncryptedDiagonalIndex(ev, docs, crypto, relin)
        t0 = time.perf_counter()
        index.precompute()
        prep_s = time.perf_counter() - t0
        storage = stored_bytes(index)
        for qi in range(queries + 1):  # first query = warm-up, discarded
            q = truncate(c["query_embeddings"][qi], D)
            ct = crypto.encrypt_query(q)
            ev.stats = OpStats()
            t0 = time.perf_counter()
            results = list(index.evaluate(ct))
            eval_ms = (time.perf_counter() - t0) * 1e3
            scores = np.concatenate([crypto.decrypt(r) for r in results])[: len(docs)]
            err = np.abs(scores - docs @ q)
            if qi == 0:
                continue
            ops = ev.stats.to_dict()
            rows.append({"mode": mode, "documents": len(docs), "dimension": D, "query": qi,
                         "eval_ms": eval_ms, "max_abs_error": float(err.max()),
                         "rms_error": float(np.sqrt((err**2).mean())),
                         "top10_same": bool(set(np.argsort(-scores)[:10]) == set(np.argsort(-(docs @ q))[:10])),
                         "preprocess_s": prep_s, "server_storage_bytes": storage,
                         "upload_bytes": getattr(index, "upload_bytes", 0),
                         "relin_key_bytes": relin_bytes if mode == "ct_x_ct" else 0,
                         "relin_keygen_ms": relin_ms if mode == "ct_x_ct" else 0,
                         "result_bytes": sum(len(to_bytes(r)) for r in results),
                         **{f"n_{k}": v for k, v in ops["count"].items()},
                         **{f"ms_{k}": v for k, v in ops["ms"].items()}})
        print(f"[E7] {mode} M={len(docs)}: median eval "
              f"{np.median([r['eval_ms'] for r in rows if r['mode'] == mode]):.1f} ms, "
              f"storage {storage / 1e6:.0f} MB, preprocessing {prep_s:.1f} s", flush=True)
        del index
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10_000])
    parser.add_argument("--queries", type=int, default=5)
    args = parser.parse_args()
    params = CkksParams()
    rows = []
    for size in args.sizes:
        rows += run(size, args.queries, params)
    write_csv("encrypted_database", rows, {"params": params.to_dict(), "dimension": D,
                                           "note": "single user key; exploratory"})


if __name__ == "__main__":
    main()
