"""RQ6, step 1: collect HONEST CKKS outputs for tolerance calibration and evaluation.

Design (fixed before any adversarial experiment was run):
  * FiQA queries are split once by a seeded permutation (seed 4410, a SIMULATION seed):
    the first 200 are CALIBRATION queries, the remaining 448 EVALUATION queries.
  * Calibration runs use key sets 0-2; evaluation runs use fresh key sets 3-5. The honest
    error depends on the rotation keys (report, section 6.1), so evaluation never reuses
    a calibration key set.
  * For each query we store the CKKS error eta = y_decrypted - D q (float32; |eta| ~ 1e-7,
    so float32 storage changes it by ~1e-14). No keys, challenges or ciphertexts are saved.

Output: results/verification/raw/honest_<method>_d<d>_M<M>.npz
"""

from __future__ import annotations

import json
import time

import numpy as np
from common import ROOT, Setup, environment

from ciphersearch.client import ClientCrypto
from ciphersearch.commitments import derive_dimension
from ciphersearch.config import load_config

OUT = ROOT / "results" / "verification" / "raw"
# (method, dimension, documents, calibration queries per key set, evaluation queries per key set)
PLAN = [("diagonal", 256, 5000, 20, 40), ("packed", 256, 5000, 10, 20),
        ("naive", 256, 1000, 5, 10), ("diagonal", 768, 5000, 10, 20)]
KEYSETS = {"calibration": (0, 1, 2), "evaluation": (3, 4, 5)}


def main() -> None:
    params = load_config(ROOT / "configs" / "default.yaml")["ckks"]
    docs_all = np.load(ROOT / "data" / "embeddings" / "documents.npy")
    queries_all = np.load(ROOT / "data" / "embeddings" / "queries.npy")
    order = np.random.default_rng(4410).permutation(len(queries_all))
    split_queries = {"calibration": order[:200], "evaluation": order[200:]}
    OUT.mkdir(parents=True, exist_ok=True)
    env_start = environment()

    for method, dim, M, n_cal, n_eval in PLAN:
        D = derive_dimension(docs_all[:M], dim)
        errors, splits, keysets, qids, ms = [], [], [], [], []
        for split, per_keyset in (("calibration", n_cal), ("evaluation", n_eval)):
            pool = iter(split_queries[split])
            for ks in KEYSETS[split]:
                crypto = ClientCrypto(params)  # a fresh secret key and fresh rotation keys
                setup = Setup(crypto, method, D)
                for _ in range(per_keyset):
                    qi = int(next(pool))
                    q = derive_dimension(queries_all[qi], dim)
                    t0 = time.perf_counter()
                    _, scores = setup.run(q)
                    ms.append((time.perf_counter() - t0) * 1e3)
                    errors.append((scores - D @ q).astype(np.float32))
                    splits.append(split), keysets.append(ks), qids.append(qi)
            print(f"  {method} d={dim} M={M} {split}: {len(errors)} queries so far", flush=True)
        errors = np.stack(errors)
        rms = np.sqrt(np.mean(errors.astype(np.float64) ** 2, axis=1))
        np.savez(OUT / f"honest_{method}_d{dim}_M{M}.npz", errors=errors, split=np.array(splits),
                 keyset=np.array(keysets), query_index=np.array(qids), query_ms=np.array(ms))
        for s in ("calibration", "evaluation"):
            sel = np.array(splits) == s
            print(f"{method} d={dim} M={M} {s}: per-score RMS max {rms[sel].max():.2e}, "
                  f"median {np.median(rms[sel]):.2e}; max |eta| {np.abs(errors[sel]).max():.2e}", flush=True)
    (OUT / "honest_runs.env.json").write_text(json.dumps(
        {"start": env_start, "end": environment(), "plan": PLAN,
         "split_seed": 4410, "keysets": KEYSETS}, indent=2))


if __name__ == "__main__":
    main()
