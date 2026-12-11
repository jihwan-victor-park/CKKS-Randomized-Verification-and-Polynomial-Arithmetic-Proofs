"""Milestone 1 smoke test: can this machine run every CKKS operation CipherSearch needs?

Deliberately self-contained (it does not import `ciphersearch`) so that it answers
one question only: does the cryptographic backend work here?

Run:  python scripts/smoke_test.py
Exits non-zero if any check fails.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import tenseal
import tenseal.sealapi as seal

N = 8192
MODULUS_BITS = [60, 40, 40, 60]
SCALE = 2.0**40
TOL = 1e-4  # absolute tolerance for values of magnitude < 100

results: list[dict] = []


def check(name: str, got, want, tol: float = TOL) -> None:
    got, want = np.atleast_1d(got).astype(float), np.atleast_1d(want).astype(float)
    err = float(np.max(np.abs(got - want)))
    ok = err <= tol
    results.append({"check": name, "max_abs_error": err, "passed": ok})
    shown = np.array2string(got[:4], precision=9, suppress_small=True)
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<44} got {shown}  max|err|={err:.2e}")


def main() -> int:
    # 1. Context. SEAL validates the parameters against the 128-bit table here.
    parms = seal.EncryptionParameters(seal.SCHEME_TYPE.CKKS)
    parms.set_poly_modulus_degree(N)
    parms.set_coeff_modulus(seal.CoeffModulus.Create(N, MODULUS_BITS))
    ctx = seal.SEALContext(parms, True, seal.SEC_LEVEL_TYPE.TC128)
    assert ctx.parameters_set(), ctx.parameters_error_message()
    max_bits = seal.CoeffModulus.MaxBitCount(N, seal.SEC_LEVEL_TYPE.TC128)
    print(f"TenSEAL {tenseal.__version__} (Microsoft SEAL) | {platform.machine()} | "
          f"Python {platform.python_version()}")
    print(f"N={N}, modulus bits={MODULUS_BITS} (sum {sum(MODULUS_BITS)} <= {max_bits} "
          f"allowed at 128-bit classical), scale=2^40\n")

    # 2. Keys. Galois keys only for the shifts we use.
    keygen = seal.KeyGenerator(ctx)
    sk, pk, gk = keygen.secret_key(), seal.PublicKey(), seal.GaloisKeys()
    keygen.create_public_key(pk)
    # The Python binding accepts Galois ELEMENTS here: step k <-> 3^k mod 2N
    # (a negative step k is the element for N/2 - |k|).
    keygen.create_galois_keys([pow(3, k % (N // 2), 2 * N) for k in (1, 2, -1)], gk)
    encoder, encryptor = seal.CKKSEncoder(ctx), seal.Encryptor(ctx, pk)
    evaluator, decryptor = seal.Evaluator(ctx), seal.Decryptor(ctx, sk)
    slots = encoder.slot_count()
    top = ctx.first_parms_id()

    def encode(v, parms_id=top):
        pt = seal.Plaintext()
        encoder.encode(list(map(float, v)), parms_id, SCALE, pt)
        return pt

    def encrypt(v):
        ct = seal.Ciphertext()
        encryptor.encrypt(encode(v), ct)
        return ct

    def decrypt(ct):
        pt = seal.Plaintext()
        decryptor.decrypt(ct, pt)
        return np.array(encoder.decode_double(pt))

    check("slot capacity is N/2", slots, N // 2, 0)

    q, d = [1.0, 2, 3, 4], [5.0, 6, 7, 8]
    signed, decimal = [-1.5, 0.25, 0.0, 3.125], [0.1, -0.2, 0.3, -0.4]

    # 3. Encode/encrypt/decrypt
    check("encrypt -> decrypt", decrypt(encrypt(q))[:4], q)
    check("encrypt -> decrypt (negative, decimal)", decrypt(encrypt(signed))[:4], signed)

    # 4. Addition
    s = seal.Ciphertext()
    evaluator.add(encrypt(q), encrypt(d), s)
    check("homomorphic addition", decrypt(s)[:4], np.add(q, d))

    # 5. Ciphertext x plaintext, plus rescale
    def mul_plain(a, b):
        ct = seal.Ciphertext()
        evaluator.multiply_plain(encrypt(a), encode(b), ct)
        evaluator.rescale_to_next_inplace(ct)
        return ct

    prod = mul_plain(q, d)
    check("ciphertext x plaintext + rescale", decrypt(prod)[:4], [5, 12, 21, 32])
    check("ciphertext x plaintext keeps 2 components", prod.size(), 2, 0)

    # 6. Rotation: establish the direction empirically, over the whole slot domain.
    ramp = np.arange(slots, dtype=float)
    r = seal.Ciphertext()
    evaluator.rotate_vector(encrypt(ramp), 1, gk, r)
    check("rotate(+1) is a LEFT rotation: [j] -> v[j+1]", decrypt(r), np.roll(ramp, -1))
    evaluator.rotate_vector(encrypt(ramp), -1, gk, r)
    check("rotate(-1) is a RIGHT rotation", decrypt(r), np.roll(ramp, 1))

    # 7. Encrypted dot product by explicit rotate-and-add. The score is in slot 0.
    def dot(a, b):
        acc = mul_plain(a, b)
        for shift in (1, 2):
            rot = seal.Ciphertext()
            evaluator.rotate_vector(acc, shift, gk, rot)
            evaluator.add_inplace(acc, rot)
        return decrypt(acc)

    out = dot(q, d)
    check("encrypted dot product [1,2,3,4].[5,6,7,8] = 70", out[0], 70)
    print(f"       slots 0..3 = {np.round(out[:4], 6)}  <- only slot 0 is a valid score, "
          "because the rotation domain is 4096 slots, not 4")
    check("dot product, negatives and decimals", dot(signed, decimal)[0], np.dot(signed, decimal))

    # 8. Randomized encryption
    a, b = encrypt(q), encrypt(q)
    differ = any(a.data(i) != b.data(i) for i in range(16))
    check("same plaintext, different ciphertexts", differ, True, 0)

    ok = all(r["passed"] for r in results)
    out_path = Path(__file__).resolve().parents[1] / "results" / "raw" / "smoke_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"N": N, "modulus_bits": MODULUS_BITS, "scale_log2": 40, "slots": slots,
         "tenseal": tenseal.__version__, "checks": results}, indent=2))
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SMOKE TEST FAILED'}  ({out_path.name} written)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
