"""RQ6, cost: randomized audit versus recomputing D q, single-threaded.

Data: random unit vectors (SIMULATION seed 4410). Costs depend only on M and d, not on
the values. BLAS is pinned to one thread (common.py) for every measurement, including
the NumPy recomputation baseline, so the comparison is fair to both sides.

Two ways to store a challenge are timed:
  seeded  32-byte seed + w; r regenerated with SHAKE-256 at verification time (default)
  stored  r kept in memory + w; no regeneration, but 8M bytes per challenge
"""

from __future__ import annotations

import time

import numpy as np
from common import ROOT, Recorder, synthetic  # noqa: F401

from ciphersearch.verification import (AuditBinding, expand_challenge, prepare_audit_challenges,
                                       validate_scores, verify_multiple_challenges)

SIZES, DIMS, KS = (100, 500, 1000, 5000, 10_000), (128, 256, 512, 768), (1, 2, 4, 8)
SCHEMA = """experiment_id timestamp document_count dimension challenges full_recompute_us
online_seeded_us online_stored_us validate_us expand_us offline_per_challenge_us
offline_single_challenge_us storage_seeded_bytes storage_stored_bytes matrix_bytes_float32
status""".split()


def median_us(fn, reps):
    fn()  # warm-up
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append(time.perf_counter_ns() - t0)
    return float(np.median(out)) / 1e3


def main() -> None:
    rec = Recorder({"output": "results/verification"}, "audit_cost", SCHEMA)
    for M in SIZES:
        for d in DIMS:
            q, D = synthetic(M, d, 4410)
            y = D @ q
            reps = 200 if M * d <= 1_000_000 else 60
            full = median_us(lambda: D @ q, reps)
            binding = AuditBinding("00" * 32, d, M)
            t0 = time.perf_counter_ns()
            pool = prepare_audit_challenges(D, 64, binding)
            offline = (time.perf_counter_ns() - t0) / 64 / 1e3
            single = median_us(lambda: prepare_audit_challenges(D, 1, binding), max(5, reps // 10))
            records = pool.take(8)
            stored = [(r.challenge(M), r.w) for r in records]
            validate = median_us(lambda: validate_scores(y, M), reps)
            expand = median_us(lambda: expand_challenge(records[0].seed, M), reps)
            for k in KS:
                seeded = median_us(lambda: verify_multiple_challenges(q, y, records[:k], 1.0), reps)
                stored_t = median_us(lambda: [abs(r @ y - w @ q) <= 1.0 for r, w in stored[:k]], reps)
                rec.add(document_count=M, dimension=d, challenges=k, full_recompute_us=full,
                        online_seeded_us=seeded, online_stored_us=stored_t, validate_us=validate,
                        expand_us=expand, offline_per_challenge_us=offline,
                        offline_single_challenge_us=single, storage_seeded_bytes=k * (32 + 8 * d),
                        storage_stored_bytes=k * (8 * M + 8 * d), matrix_bytes_float32=4 * M * d)
            print(f"  M={M:>6} d={d}: recompute {full:8.1f} us | audit k=4 seeded "
                  f"{rec.rows[-2]['online_seeded_us']:7.1f} us, stored {rec.rows[-2]['online_stored_us']:6.1f} us"
                  f" | offline {offline:8.1f} us/challenge", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
