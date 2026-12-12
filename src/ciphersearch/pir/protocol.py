"""PIR client (holds the secret key) and server (cannot decrypt).

Query.   The client wants record `idx`. Records are split into chunks of R = N/2. For each
         chunk c it encrypts a vector that is one-hot at idx mod R if c is idx's chunk and
         all-zero otherwise, repeated with period p so that a cyclic rotation by k reads
         position (j + k) mod p. Every chunk gets a ciphertext, so the server cannot tell
         which chunk is the target.
Answer.  The server computes  sum_c A_c · q_c  with the same Halevi–Shoup baby-step/
         giant-step diagonal method used for encrypted search (ciphersearch.diagonal_search):
             out[j] = sum_k diag_k[j] · rot_k(q)[j],   diag_k[j] = A[j, (j + k) mod p]
         It must multiply every record's data, so its work is linear in the database size.
         The result is mod-switched to the last prime to shrink the download.
Decode.  The client decrypts, refuses a ciphertext with no noise budget left, and turns
         slots back into bytes. It then verifies the authenticated payload (Merkle proof
         against the pinned manifest); that check, not PIR, provides integrity.

Privacy argument (honest-but-curious server): the server sees only fresh BFV encryptions
under a key it does not have; by RLWE they are indistinguishable from encryptions of any
other index. It still sees that a fetch happened, when, how many fetches, and the client's
network identity. Single-server PIR does not hide those.
"""

from __future__ import annotations

import time

import numpy as np
import tenseal.sealapi as seal

from ..ckks_backend import OpStats, from_bytes, galois_element, to_bytes
from ..packing import bsgs_split, next_power_of_two
from .bfv import BfvParams, make_context
from .database import PirDatabase, slots_to_payload


def layout(num_columns: int, column_slots: int, params: BfvParams) -> dict:
    """Shape of the computation; client and server must agree on it."""
    R = params.row_slots
    period = R if num_columns > R else max(2, next_power_of_two(num_columns))
    n1, n2 = bsgs_split(period)
    return {"row_slots": R, "chunks": -(-num_columns // R), "period": period, "n1": n1, "n2": n2,
            "groups": -(-column_slots // R)}


def rotation_steps(shape: dict) -> list[int]:
    return ([1] if shape["n1"] > 1 else []) + ([shape["n1"]] if shape["n2"] > 1 else [])


class _Batch:
    def __init__(self, context, params: BfvParams) -> None:
        self.context, self.params = context, params
        self.encoder = seal.BatchEncoder(context)
        self.evaluator = seal.Evaluator(context)

    def plaintext(self, row0: np.ndarray, ntt: bool):
        full = np.zeros(self.params.ring_dimension, dtype=np.int64)
        full[: len(row0)] = row0
        pt = seal.Plaintext()
        self.encoder.encode(full.tolist(), pt)
        if ntt:
            self.evaluator.transform_to_ntt_inplace(pt, self.context.first_parms_id())
        return pt


class PirServer:
    """Untrusted. Holds the (public) padded database; never holds a secret key."""

    def __init__(self, database: PirDatabase, params: BfvParams = BfvParams()) -> None:
        self.db, self.params = database, params
        self.context = make_context(params)
        self.evaluator = seal.Evaluator(self.context)
        self.batch = _Batch(self.context, params)
        self.shape = layout(database.num_columns, database.column_slots, params)
        self.galois_keys = None
        self.stats = OpStats()
        self._plain: dict[tuple[int, int, int], object] = {}

    def load_galois_keys(self, data: bytes) -> None:
        self.galois_keys = from_bytes(seal.GaloisKeys, self.context, data)

    def _diagonal(self, chunk: int, group: int, k: int) -> np.ndarray:
        s, R, p = self.shape, self.shape["row_slots"], self.shape["period"]
        j = np.arange(R)
        rows = group * R + j                       # slot position inside the record
        cols = chunk * R + (j + k) % p             # record index
        valid = (rows < self.db.column_slots) & (cols < self.db.num_columns)
        diag = np.zeros(R, dtype=np.int64)
        diag[valid] = self.db.slots[cols[valid], rows[valid]]
        giant = (k // s["n1"]) * s["n1"]
        return np.roll(diag, giant)                # = rot_{-giant}(diag), pulled out of the sum

    def precompute(self) -> float:
        """Encode every diagonal in NTT form (offline). Returns seconds."""
        t0 = time.perf_counter()
        s = self.shape
        for c in range(s["chunks"]):
            for g in range(s["groups"]):
                for k in range(s["period"]):
                    diag = self._diagonal(c, g, k)
                    self._plain[c, g, k] = self.batch.plaintext(diag, ntt=True) if diag.any() else None
        return time.perf_counter() - t0

    def stored_plaintext_bytes(self) -> int:
        n = sum(1 for v in self._plain.values() if v is not None)
        primes = len(self.context.first_context_data().parms().coeff_modulus())
        return n * primes * self.params.ring_dimension * 8

    def _rotate(self, ct, step: int):
        if self.galois_keys is None or not self.galois_keys.has_key(
                galois_element(step, self.params.ring_dimension)):
            raise ValueError(f"no Galois key for rotation step {step}")
        out = seal.Ciphertext()
        self.stats.timed("rotate", self.evaluator.rotate_rows, ct, step, self.galois_keys, out)
        return out

    def answer(self, query_blobs: list[bytes]) -> list[bytes]:
        s, ev = self.shape, self.evaluator
        if len(query_blobs) != s["chunks"]:
            raise ValueError("wrong number of query ciphertexts")
        self.stats = OpStats()
        queries = [from_bytes(seal.Ciphertext, self.context, b) for b in query_blobs]
        baby = []
        for q in queries:
            steps = [q]
            for _ in range(s["n1"] - 1):
                steps.append(self._rotate(steps[-1], 1))
            for ct in steps:
                self.stats.timed("ntt", ev.transform_to_ntt_inplace, ct)
            baby.append(steps)
        out = []
        for g_out in range(s["groups"]):
            acc = None
            for g in reversed(range(s["n2"])):
                inner = None
                for c in range(s["chunks"]):
                    for h in range(s["n1"]):
                        key = (c, g_out, g * s["n1"] + h)
                        pt = self._plain.get(key) if key in self._plain else self._encode(key)
                        if pt is None:
                            continue
                        term = seal.Ciphertext()
                        self.stats.timed("multiply_plain", ev.multiply_plain, baby[c][h], pt, term)
                        if inner is None:
                            inner = term
                        else:
                            self.stats.timed("add", ev.add_inplace, inner, term)
                if inner is not None:
                    self.stats.timed("ntt", ev.transform_from_ntt_inplace, inner)
                if acc is None:
                    acc = inner
                else:
                    acc = self._rotate(acc, s["n1"])
                    if inner is not None:
                        self.stats.timed("add", ev.add_inplace, acc, inner)
            self.stats.timed("mod_switch", ev.mod_switch_to_inplace, acc, self.context.last_parms_id())
            out.append(to_bytes(acc))
        return out

    def _encode(self, key):
        diag = self._diagonal(*key)
        return self.batch.plaintext(diag, ntt=True) if diag.any() else None


class PirClient:
    """Holds the BFV secret key in memory only."""

    def __init__(self, num_records: int, slots_per_record: int, records_per_column: int = 1,
                 params: BfvParams = BfvParams()) -> None:
        self.params, self.num_records, self.slots_per_record = params, num_records, slots_per_record
        self.records_per_column = records_per_column
        self.num_columns = -(-num_records // records_per_column)
        self.context = make_context(params)
        self.batch = _Batch(self.context, params)
        self.shape = layout(self.num_columns, records_per_column * slots_per_record, params)
        self._keygen = seal.KeyGenerator(self.context)
        secret = self._keygen.secret_key()
        self._encryptor = seal.Encryptor(self.context, secret)  # symmetric: seed-compressed
        self._decryptor = seal.Decryptor(self.context, secret)
        self.last_noise_budget: list[int] = []

    def galois_keys_bytes(self) -> bytes:
        elements = [galois_element(s, self.params.ring_dimension) for s in rotation_steps(self.shape)]
        return to_bytes(self._keygen.create_galois_keys(elements))

    def query(self, index: int) -> list[bytes]:
        if not 0 <= index < self.num_records:
            raise ValueError("index out of range")
        s, R = self.shape, self.shape["row_slots"]
        target_chunk, offset = divmod(index // self.records_per_column, R)
        blobs = []
        for c in range(s["chunks"]):
            row = np.zeros(R, dtype=np.int64)
            if c == target_chunk:
                row[offset % s["period"] :: s["period"]] = 1  # one-hot, repeated with period p
            blobs.append(to_bytes(self._encryptor.encrypt_symmetric(self.batch.plaintext(row, ntt=False))))
        return blobs

    def decode(self, response_blobs: list[bytes], index: int) -> bytes:
        if len(response_blobs) != self.shape["groups"]:
            raise ValueError("wrong number of response ciphertexts")
        R, values = self.shape["row_slots"], []
        self.last_noise_budget = []
        for blob in response_blobs:
            ct = from_bytes(seal.Ciphertext, self.context, blob)
            budget = self._decryptor.invariant_noise_budget(ct)
            self.last_noise_budget.append(budget)
            if budget <= 0:
                raise ValueError("response has no noise budget left; decryption would be wrong")
            pt = seal.Plaintext()
            self._decryptor.decrypt(ct, pt)
            values.append(np.array(self.batch.encoder.decode_uint64(pt), dtype=np.int64)[:R])  # in [0, t)
        start = (index % self.records_per_column) * self.slots_per_record
        slots = np.concatenate(values)[start : start + self.slots_per_record]
        return slots_to_payload(slots, self.params.bytes_per_slot)
