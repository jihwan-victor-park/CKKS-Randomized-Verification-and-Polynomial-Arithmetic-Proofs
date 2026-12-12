"""BFV parameters for PIR.

N = 8192 with SEAL's 128-bit default coefficient modulus (218 bits, checked by SEAL with
TC128). Batching packs N integers mod t into N slots arranged as two rows of N/2; row
rotations act on each row cyclically. Only row 0 carries data, so the usable cyclic vector
has R = N/2 = 4096 slots.

The plaintext modulus t is a prime with t ≡ 1 (mod 2N), required for batching. Each slot
stores `bytes_per_slot` bytes, so t must exceed 256^bytes_per_slot. Larger t means more
bytes per slot (fewer slots per record) but more noise per multiplication; with 3 bytes per
slot (t ≈ 2^24.x) the measured noise budget after the response is shrunk to one prime stays
positive (checked by tests and on every decryption).
"""

from __future__ import annotations

from dataclasses import dataclass

import tenseal.sealapi as seal


@dataclass(frozen=True)
class BfvParams:
    ring_dimension: int = 8192
    bytes_per_slot: int = 3

    @property
    def row_slots(self) -> int:
        return self.ring_dimension // 2

    @property
    def plain_bits(self) -> int:
        return 8 * self.bytes_per_slot + 1  # a prime of this many bits exceeds 256^bytes

    def to_dict(self) -> dict:
        return {"ring_dimension": self.ring_dimension, "bytes_per_slot": self.bytes_per_slot}

    @classmethod
    def from_dict(cls, d: dict) -> "BfvParams":
        return cls(int(d["ring_dimension"]), int(d["bytes_per_slot"]))


def make_context(params: BfvParams):
    sp = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    sp.set_poly_modulus_degree(params.ring_dimension)
    sp.set_coeff_modulus(seal.CoeffModulus.BFVDefault(params.ring_dimension, seal.SEC_LEVEL_TYPE.TC128))
    sp.set_plain_modulus(seal.PlainModulus.Batching(params.ring_dimension, params.plain_bits))
    context = seal.SEALContext(sp, True, seal.SEC_LEVEL_TYPE.TC128)
    if not context.parameters_set():
        raise ValueError(f"rejected BFV parameters: {context.parameters_error_message()}")
    t = sp.plain_modulus().value()
    if t <= 256 ** params.bytes_per_slot:
        raise ValueError("plaintext modulus too small for the slot packing")
    return context
