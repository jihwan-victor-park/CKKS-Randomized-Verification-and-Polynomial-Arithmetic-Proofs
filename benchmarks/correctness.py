"""Experiment 1 (RQ1): do decrypted scores match NumPy?

Writes one summary row per (method, dimension, size, seed) and, for the histogram, every
signed per-document error.
"""

import numpy as np

from common import ClientCrypto, METHODS, Recorder, Setup, parse_config, synthetic


def main() -> None:
    cfg = parse_config()
    c, rec = cfg["correctness"], Recorder(cfg, "correctness")
    crypto = ClientCrypto(cfg["ckks"])
    errors = {m: [] for m in METHODS}
    for dim in c["dimensions"]:
        for size in c["sizes"]:
            for s in range(c["seeds"]):
                seed = cfg["seed"] + s
                query, docs = synthetic(size, dim, seed)
                for method in METHODS:
                    row, scores = Setup(crypto, method, docs).run(query)
                    rec.add(dataset="synthetic", random_seed=seed, **row)
                    errors[method].append(scores - docs @ query)
        print(f"[correctness] d={dim} done", flush=True)
    rec.save()
    np.savez_compressed(rec.raw / "correctness_errors.npz",
                        **{m: np.concatenate(e) for m, e in errors.items()})


if __name__ == "__main__":
    main()
