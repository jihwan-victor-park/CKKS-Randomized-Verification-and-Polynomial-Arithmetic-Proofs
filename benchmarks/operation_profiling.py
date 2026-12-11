"""Experiment 5: the cost of each primitive, measured in isolation."""

import time

import numpy as np
import tenseal.sealapi as seal

from common import ClientCrypto, Evaluation, Recorder, parse_config, to_bytes, top_k

SCHEMA = ["operation", "level", "kind", "iteration", "microseconds", "bytes"]


def main() -> None:
    cfg = parse_config()
    n, params = cfg["profiling"]["iterations"], cfg["ckks"]
    rec = Recorder(cfg, "operation_profiling", SCHEMA)
    crypto = ClientCrypto(params)
    steps = [2**i for i in range(8)]
    keys = crypto.galois_keys(steps)
    ev = Evaluation(params, keys)
    rng = np.random.default_rng(cfg["seed"])
    values = rng.normal(size=params.slots) / np.sqrt(params.slots)
    scores = rng.normal(size=1000)

    def measure(name, fn, *, level="", kind="online", iterations=n, size="NA"):
        for _ in range(max(2, iterations // 20)):
            fn()  # warm-up
        for i in range(iterations):
            t0 = time.perf_counter_ns()
            fn()
            rec.add(operation=name, level=level, kind=kind, iteration=i,
                    microseconds=(time.perf_counter_ns() - t0) / 1e3, bytes=size)

    fresh = crypto.encrypt(values)             # 3 primes
    pt = ev.encode(values)
    product = ev.multiply_plain(fresh, pt)     # 3 primes, scale 2^80
    rescaled = ev.multiply_plain(fresh, pt)
    ev.rescale(rescaled)                       # 2 primes
    final = ev.multiply_plain(fresh, pt)
    ev.rescale(final)
    ev.shrink(final)                           # 1 prime
    out, raw = seal.Ciphertext(), ev.evaluator

    few = max(10, n // 25)
    measure("context generation", lambda: Evaluation(params), kind="setup", iterations=few)
    measure("secret key generation", lambda: seal.KeyGenerator(ev.context), kind="setup", iterations=few)
    measure("rotation key generation (8 keys)", lambda: crypto.galois_keys(steps), kind="setup",
            iterations=few, size=len(crypto.galois_keys_bytes(steps)))
    measure("plaintext encoding", lambda: ev.encode(values), kind="offline")
    measure("query encryption (incl. encoding)", lambda: crypto.encrypt(values))
    measure("plaintext multiplication", lambda: raw.multiply_plain(fresh, pt, out), level="3 primes")
    measure("rescale", lambda: raw.rescale_to_next(product, out), level="3 -> 2 primes")
    measure("rotation", lambda: raw.rotate_vector(fresh, 1, keys, out), level="3 primes")
    measure("rotation", lambda: raw.rotate_vector(rescaled, 1, keys, out), level="2 primes")
    acc = crypto.encrypt(values)
    measure("addition", lambda: raw.add(acc, fresh, out), level="3 primes")
    measure("addition", lambda: raw.add(rescaled, rescaled, out), level="2 primes")
    measure("modulus switch", lambda: raw.mod_switch_to_next(rescaled, out), level="2 -> 1 primes")
    seeded = crypto.encrypt_bytes(values)
    measure("query encryption + serialization", lambda: crypto.encrypt_bytes(values), size=len(seeded))
    measure("query deserialization", lambda: ev.load_ciphertext(seeded), size=len(seeded))
    blob = to_bytes(final)
    measure("result serialization", lambda: to_bytes(final), level="1 prime", size=len(blob))
    measure("result deserialization", lambda: ev.load_ciphertext(blob), level="1 prime", size=len(blob))
    measure("result serialization", lambda: to_bytes(rescaled), level="2 primes", size=len(to_bytes(rescaled)))
    measure("decryption + decoding", lambda: crypto.decrypt(final), level="1 prime")
    measure("top-10 of 1000", lambda: top_k(scores, 10))
    rec.save()


if __name__ == "__main__":
    main()
