"""Experiment 6 (extension): other CKKS parameters, all 128-bit secure.

This also answers "was naive search handicapped by a ring sized for packing?": the
N=4096 rows are naive search tuned independently in a smaller, cheaper ring.
"""

import numpy as np

from common import ClientCrypto, METHODS, Recorder, Setup, parse_config, synthetic
from ciphersearch.config import CkksParams

CONFIGURATIONS = [
    CkksParams(8192, (60, 40, 40, 60), 40),    # default, depth 2
    CkksParams(8192, (60, 40, 60), 40),        # depth 1: all this workload needs
    CkksParams(8192, (50, 30, 50), 30),        # depth 1, lower precision
    CkksParams(4096, (40, 28, 40), 28),        # small ring, 109-bit budget, low precision
    CkksParams(16384, (60, 40, 40, 60), 40),   # larger ring, twice the slots
]


def main() -> None:
    cfg = parse_config()
    c, rec = cfg["parameters"], Recorder(cfg, "parameter_sensitivity")
    rng = np.random.default_rng(cfg["seed"])
    query, docs = synthetic(c["documents"], c["dimension"], cfg["seed"])
    for params in CONFIGURATIONS:
        crypto = ClientCrypto(params)
        setups = {m: Setup(crypto, m, docs) for m in METHODS}
        for rep in range(-1, c["repetitions"]):
            for method in rng.permutation(list(METHODS)):
                row, _ = setups[method].run(query)
                if rep >= 0:
                    rec.add(dataset="synthetic", random_seed=cfg["seed"], repetition=rep, **row)
        print(f"[parameter_sensitivity] N={params.ring_dimension} {params.modulus_bits} done", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
