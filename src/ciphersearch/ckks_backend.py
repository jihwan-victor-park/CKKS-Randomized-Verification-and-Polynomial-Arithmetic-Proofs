"""CKKS operations available to ANYONE, including the untrusted server.

This module has no way to create, hold or use a secret key: no KeyGenerator, no
Encryptor, no Decryptor. Those live in `client.py`. `tests/test_client_server.py`
enforces the split.

Backend: Microsoft SEAL through `tenseal.sealapi`. Every homomorphic operation goes
through `Evaluation`, which counts and times it, so reported operation counts are
observed rather than predicted.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections import defaultdict

import numpy as np
import tenseal.sealapi as seal

from .config import CkksParams


class OpStats:
    """Counts and cumulative nanoseconds per homomorphic operation."""

    def __init__(self) -> None:
        self.count: dict[str, int] = defaultdict(int)
        self.ns: dict[str, int] = defaultdict(int)

    def timed(self, op: str, fn, *args):
        t0 = time.perf_counter_ns()
        out = fn(*args)
        self.ns[op] += time.perf_counter_ns() - t0
        self.count[op] += 1
        return out

    def to_dict(self) -> dict:
        return {"count": dict(self.count), "ms": {k: v / 1e6 for k, v in self.ns.items()}}


def galois_element(step: int, ring_dimension: int) -> int:
    """Galois element for a LEFT rotation by `step` slots.

    Rotating slots is the ring automorphism X -> X^g with g = 3^step mod 2N. The
    TenSEAL binding wants g itself, not the step, when generating keys.
    """
    return pow(3, step % (ring_dimension // 2), 2 * ring_dimension)


def to_bytes(obj) -> bytes:
    """Serialize a SEAL object. The binding only writes files, hence the temp file."""
    fd, path = tempfile.mkstemp(prefix="ciphersearch-")
    os.close(fd)
    try:
        obj.save(path)
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def from_bytes(cls, context, data: bytes):
    """Deserialize; SEAL validates the object against `context`."""
    fd, path = tempfile.mkstemp(prefix="ciphersearch-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        obj = cls()
        obj.load(context, path)
        return obj
    finally:
        os.unlink(path)


class Evaluation:
    """Public-side CKKS: encode plaintexts and compute on ciphertexts."""

    def __init__(self, params: CkksParams, galois_keys=None) -> None:
        sp = seal.EncryptionParameters(seal.SCHEME_TYPE.CKKS)
        sp.set_poly_modulus_degree(params.ring_dimension)
        sp.set_coeff_modulus(seal.CoeffModulus.Create(params.ring_dimension, list(params.modulus_bits)))
        # TC128 makes SEAL reject anything below 128-bit classical security.
        self.context = seal.SEALContext(sp, True, seal.SEC_LEVEL_TYPE.TC128)
        if not self.context.parameters_set():
            raise ValueError(f"rejected CKKS parameters: {self.context.parameters_error_message()}")
        self.params = params
        self.slots = params.slots
        self.encoder = seal.CKKSEncoder(self.context)
        self.evaluator = seal.Evaluator(self.context)
        self.galois_keys = galois_keys
        self.stats = OpStats()

    def load_galois_keys(self, data: bytes) -> None:
        self.galois_keys = from_bytes(seal.GaloisKeys, self.context, data)

    # -- encoding --------------------------------------------------------------------
    def encode(self, values: np.ndarray):
        """Real vector -> CKKS plaintext (stored in NTT form, ready for multiplication)."""
        pt = seal.Plaintext()
        self.stats.timed("encode", self.encoder.encode, np.asarray(values, float).tolist(),
                         self.context.first_parms_id(), self.params.scale, pt)
        return pt

    # -- homomorphic operations ------------------------------------------------------
    def multiply_plain(self, ct, pt):
        out = seal.Ciphertext()
        self.stats.timed("multiply_plain", self.evaluator.multiply_plain, ct, pt, out)
        return out

    def rescale(self, ct) -> None:
        """Divide the scale (now 2^80) back down to ~2^40 and drop one prime. In place."""
        self.stats.timed("rescale", self.evaluator.rescale_to_next_inplace, ct)

    def rotate(self, ct, step: int):
        """LEFT rotation: new slot j = old slot (j + step) mod S."""
        if self.galois_keys is None or not self.galois_keys.has_key(
                galois_element(step, self.params.ring_dimension)):
            # Without the exact key SEAL would silently chain several key switches,
            # which would make our rotation counts wrong.
            raise ValueError(f"no Galois key for rotation step {step}")
        out = seal.Ciphertext()
        self.stats.timed("rotate", self.evaluator.rotate_vector, ct, step, self.galois_keys, out)
        return out

    def add_inplace(self, ct, other) -> None:
        self.stats.timed("add", self.evaluator.add_inplace, ct, other)

    def shrink(self, ct) -> None:
        """Drop the ciphertext to its last prime: same message, smaller download. In place."""
        self.stats.timed("mod_switch", self.evaluator.mod_switch_to_inplace, ct,
                         self.context.last_parms_id())

    # -- serialization ---------------------------------------------------------------
    def load_ciphertext(self, data: bytes):
        return from_bytes(seal.Ciphertext, self.context, data)
