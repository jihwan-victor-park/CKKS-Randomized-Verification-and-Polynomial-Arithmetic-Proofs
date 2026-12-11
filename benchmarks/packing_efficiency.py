"""Experiment 3 (RQ2, RQ4): operations, latency and traffic by method and dimension."""

import numpy as np

from common import ClientCrypto, METHODS, Recorder, Setup, parse_config, synthetic


def main() -> None:
    cfg = parse_config()
    c, rec = cfg["packing"], Recorder(cfg, "packing_efficiency")
    rng = np.random.default_rng(cfg["seed"])
    crypto = ClientCrypto(cfg["ckks"])
    for dim in c["dimensions"]:
        query, docs = synthetic(c["documents"], dim, cfg["seed"])
        setups = {m: Setup(crypto, m, docs) for m in METHODS}
        for rep in range(-1, c["repetitions"]):
            for method in rng.permutation(list(METHODS)):
                row, _ = setups[method].run(query)
                if rep >= 0:
                    rec.add(dataset="synthetic", random_seed=cfg["seed"], repetition=rep, **row)
        print(f"[packing_efficiency] d={dim} done", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
