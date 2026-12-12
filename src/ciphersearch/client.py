"""CLIENT side: the only module that touches the secret key.

`ClientCrypto`  generates keys, encrypts queries, decrypts scores.
`SearchClient`  talks to a CipherSearch server over HTTP.
"""

from __future__ import annotations

import time

import numpy as np
import tenseal.sealapi as seal

from . import protocol
from .ckks_backend import Evaluation, galois_element, to_bytes
from .config import CkksParams
from .methods import METHODS
from .packing import pack_query
from .plaintext import normalize_embeddings, top_k


class ClientCrypto:
    """Holds the secret key in memory only. It is never written to disk or sent."""

    def __init__(self, params: CkksParams = CkksParams()) -> None:
        self.params = params
        self.ev = Evaluation(params)  # shares encoding and parameters, has no key
        self._keygen = seal.KeyGenerator(self.ev.context)
        secret = self._keygen.secret_key()
        # Symmetric encryption: the encryptor already holds the key, and SEAL can then
        # send half of the ciphertext as a short random seed. No public key is needed.
        self._encryptor = seal.Encryptor(self.ev.context, secret)
        self._decryptor = seal.Decryptor(self.ev.context, secret)

    def galois_keys(self, steps):
        """Rotation keys for local (single-process) evaluation."""
        keys = seal.GaloisKeys()
        self._keygen.create_galois_keys(self._elements(steps), keys)
        return keys

    def galois_keys_bytes(self, steps) -> bytes:
        """Seed-compressed rotation keys, to be uploaded once per session."""
        return to_bytes(self._keygen.create_galois_keys(self._elements(steps)))

    def relin_keys(self):
        """Relinearization keys, needed only for ciphertext x ciphertext products
        (experiments/encrypted_database). The v1/v2 search never multiplies two ciphertexts."""
        keys = seal.RelinKeys()
        self._keygen.create_relin_keys(keys)
        return keys

    def relin_keys_bytes(self) -> bytes:
        return to_bytes(self._keygen.create_relin_keys())

    def _elements(self, steps) -> list[int]:
        return [galois_element(s, self.params.ring_dimension) for s in sorted(set(steps))]

    def encrypt(self, slot_values: np.ndarray):
        ct = seal.Ciphertext()
        self._encryptor.encrypt_symmetric(self.ev.encode(slot_values), ct)
        return ct

    def encrypt_bytes(self, slot_values: np.ndarray) -> bytes:
        return to_bytes(self._encryptor.encrypt_symmetric(self.ev.encode(slot_values)))

    def encrypt_query(self, query: np.ndarray):
        return self.encrypt(pack_query(query, self.params.slots))

    def encrypt_query_bytes(self, query: np.ndarray) -> bytes:
        return self.encrypt_bytes(pack_query(query, self.params.slots))

    def decrypt(self, ct) -> np.ndarray:
        pt = seal.Plaintext()
        self._decryptor.decrypt(ct, pt)
        return np.array(self.ev.encoder.decode_double(pt))


class SearchClient:
    """Query-private search against a remote server."""

    def __init__(self, url: str, dimension: int, methods=("packed",),
                 params: CkksParams = CkksParams()) -> None:
        self.url, self.dimension, self.params = url.rstrip("/"), dimension, params
        t0 = time.perf_counter_ns()
        self.crypto = ClientCrypto(params)
        steps = set().union(*(METHODS[m].rotation_steps(dimension, params.slots) for m in methods))
        keys = self.crypto.galois_keys_bytes(steps)
        self.keygen_ms = (time.perf_counter_ns() - t0) / 1e6
        self.evaluation_key_bytes = len(keys)
        meta, _ = protocol.post(f"{self.url}/session", {
            "ckks": params.to_dict(), "dimension": dimension, "methods": list(methods)}, [keys])
        self.session, self.num_docs = meta["session"], meta["num_docs"]

    def request(self, query: np.ndarray, method: str, request_id: str | None = None):
        """Encrypt a NORMALIZED query and send it. Returns (meta, blobs, timings)."""
        clock = time.perf_counter_ns
        t0 = clock()
        payload = self.crypto.encrypt_query_bytes(query)
        t1 = clock()
        meta = {"session": self.session, "method": method, "dimension": self.dimension}
        if request_id is not None:
            meta["request_id"] = request_id
        reply, blobs = protocol.post(f"{self.url}/search", meta, [payload])
        t2 = clock()
        return reply, blobs, {"encrypt_ms": (t1 - t0) / 1e6, "round_trip_ms": (t2 - t1) / 1e6,
                              "query_bytes": len(payload)}

    def decrypt_scores(self, blobs: list[bytes], method: str) -> np.ndarray:
        decrypted = (self.crypto.decrypt(self.crypto.ev.load_ciphertext(b)) for b in blobs)
        return METHODS[method].extract(decrypted, self.num_docs, self.dimension, self.params.slots)

    def search(self, embedding: np.ndarray, k: int = 10, method: str = "packed") -> dict:
        """Encrypt, send, decrypt, rank. Only ciphertext leaves this function."""
        clock = time.perf_counter_ns
        query = normalize_embeddings(np.asarray(embedding)[: self.dimension])
        meta, blobs, t = self.request(query, method)
        t2 = clock()
        scores = self.decrypt_scores(blobs, method)
        t3 = clock()
        ids, top_scores = top_k(scores, k)
        t4 = clock()
        return {"indices": ids, "scores": top_scores, "all_scores": scores,
                "encrypt_ms": t["encrypt_ms"], "round_trip_ms": t["round_trip_ms"],
                "server_eval_ms": meta["eval_ms"], "decrypt_ms": (t3 - t2) / 1e6,
                "topk_ms": (t4 - t3) / 1e6,
                "total_ms": t["encrypt_ms"] + t["round_trip_ms"] + (t4 - t2) / 1e6,
                "query_bytes": t["query_bytes"], "result_bytes": sum(map(len, blobs)),
                "result_ciphertexts": len(blobs), "ops": meta["ops"]}
