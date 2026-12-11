"""Experiment 2 (RQ1/RQ2): query latency as the database grows, at a fixed dimension."""

import numpy as np

from common import (ClientCrypto, METHODS, Recorder, Setup, parse_config, plaintext_row, synthetic)


def main() -> None:
    cfg = parse_config()
    c, rec = cfg["scalability"], Recorder(cfg, "scalability")
    rng = np.random.default_rng(cfg["seed"])
    crypto = ClientCrypto(cfg["ckks"])
    for size in c["sizes"]:
        query, docs = synthetic(size, c["dimension"], cfg["seed"])
        setups = {m: Setup(crypto, m, docs) for m in METHODS}
        for rep in range(-1, c["repetitions"]):  # rep -1 is the discarded warm-up
            for name in rng.permutation(["plaintext", *METHODS]):
                if name == "naive" and rep >= c["naive_repetitions"]:
                    continue
                if name == "naive" and rep == -1 and size > 1000:
                    continue  # a warm-up pass this long buys nothing
                row = plaintext_row(query, docs) if name == "plaintext" else setups[name].run(query)[0]
                if rep >= 0:
                    rec.add(dataset="synthetic", random_seed=cfg["seed"], repetition=rep, **row)
        print(f"[scalability] M={size} done", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
