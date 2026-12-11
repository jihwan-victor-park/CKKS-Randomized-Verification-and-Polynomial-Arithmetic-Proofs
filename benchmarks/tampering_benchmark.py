"""RQ6, detection: attacks A-H as SCORE-LEVEL SIMULATIONS on honest CKKS outputs.

Each trial starts from a real decrypted CKKS score vector of an EVALUATION query
(y = Dq + eta, eta measured), applies a corruption e, and runs the real audit with
k = 8 FRESH secret challenges; detection at k = 1, 2, 4 uses the first k of them.
Adding e to decrypted scores equals what a server achieves by adding Encode(e) to the
encrypted scores (shown on real ciphertexts in tampering_ciphertext.py), apart from
~1e-12 of extra encoding error.

Corruption choices use a SIMULATION seed (11). Challenges never do: they come from
os.urandom, so reruns give statistically equivalent, not identical, numbers.
"""

from __future__ import annotations

import numpy as np
from verification_common import CONFIGS, label, load_honest, tolerances, wilson, write_csv

from ciphersearch.verification import AuditBinding, prepare_audit_challenges, verify_result

KMAX, KS = 8, (1, 2, 4, 8)
TRIALS = 400


class Harness:
    def __init__(self, method, d, M):
        self.D, Q, eta, split, _ = load_honest(method, d, M)
        ev = split == "evaluation"
        self.Q, self.eta = Q[ev], eta[ev]
        self.M, self.d, self.config = M, d, label(method, d, M)
        self.tau = tolerances()[method].threshold(M, d)
        self.binding = AuditBinding("00" * 32, d, M)
        self.rows = []

    def honest(self, rng):
        i = int(rng.integers(len(self.Q)))
        return i, self.Q[i], self.D @ self.Q[i] + self.eta[i]

    def detect(self, q, y_received) -> np.ndarray:
        """Rejected by the first k challenges, for k = 1..8 (fresh challenges each call)."""
        recs = prepare_audit_challenges(self.D, KMAX, self.binding).take(KMAX)
        failed = np.array([not verify_result(q, y_received, r, self.tau)[0] for r in recs])
        return np.cumsum(failed) > 0

    def run(self, attack, variant, make, trials, rng, level="score-level simulation"):
        hits, sizes = np.zeros(KMAX), []
        for _ in range(trials):
            i, q, y = self.honest(rng)
            y_bad = make(i, q, y, rng)
            sizes.append(np.max(np.abs(y_bad - y)))
            hits += self.detect(q, y_bad)
        for k in KS:
            lo, hi = wilson(int(hits[k - 1]), trials)
            self.rows.append({"config": self.config, "attack": attack, "variant": variant, "level": level,
                              "k": k, "trials": trials, "detected": int(hits[k - 1]),
                              "detection_rate": hits[k - 1] / trials, "ci_low": lo, "ci_high": hi,
                              "tau": self.tau, "median_linf_change": float(np.median(sizes)),
                              "min_linf_change": float(np.min(sizes))})
        print(f"  {self.config} {attack}/{variant}: k=1 {hits[0] / trials:.3f}, k=4 {hits[3] / trials:.3f}"
              f" (median change {np.median(sizes):.1e}, tau {self.tau:.1e})", flush=True)


def single(a):
    def make(i, q, y, rng):
        out = y.copy()
        out[rng.integers(len(y))] += rng.choice([-1, 1]) * a
        return out
    return make


def several(count, a):
    def make(i, q, y, rng):
        out = y.copy()
        idx = rng.choice(len(y), count, replace=False)
        out[idx] += rng.choice([-1, 1], count) * a
        return out
    return make


def promote_to_top(i, q, y, rng):
    order = np.argsort(-y)
    target = order[rng.integers(10, 100)]  # a document ranked 11th..100th
    out = y.copy()
    out[target] = y[order[0]] + 1e-3
    return out


def minimal_top10_entry(i, q, y, rng):
    """Smallest change that pushes the 11th document into the top 10."""
    order = np.argsort(-y)
    out = y.copy()
    out[order[10]] = y[order[9]] + 1e-6
    return out


def swap_first_with_random(i, q, y, rng):
    order = np.argsort(-y)
    j = order[rng.integers(100, len(y))]
    out = y.copy()
    out[[order[0], j]] = out[[j, order[0]]]
    return out


def swap_ranks_1_2(i, q, y, rng):
    order = np.argsort(-y)
    out = y.copy()
    out[[order[0], order[1]]] = out[[order[1], order[0]]]
    return out


def full_permutation(i, q, y, rng):
    return y[rng.permutation(len(y))]


def replay(h):
    def make(i, q, y, rng):
        j = int(rng.integers(len(h.Q) - 1))
        j += j >= i  # a different evaluation query
        return h.D @ h.Q[j] + h.eta[j]  # an honest answer, but to another query
    return make


def wrong_database(h, kind, size=None):
    def make(i, q, y, rng):
        D = h.D.copy()
        if kind == "replace-one":
            a, b = rng.choice(len(D), 2, replace=False)
            D[a] = D[b]
        elif kind == "perturb-all":
            D = D + size * rng.normal(size=D.shape) / np.sqrt(D.shape[1])
            D /= np.linalg.norm(D, axis=1, keepdims=True)
        return D @ q + h.eta[i]
    return make


def orthogonal_known_challenge(h, rng, trials=200):
    """Attack G, educational: the challenge leaked to the server. Score-level simulation."""
    rows = []
    for _ in range(trials):
        i, q, y = h.honest(rng)
        (leaked,) = prepare_audit_challenges(h.D, 1, h.binding).take(1)
        r = leaked.challenge(h.M)
        v = np.zeros(h.M)
        v[rng.integers(h.M)] = 1.0  # the server wants to change one document's score...
        e = v - (r @ v) / (r @ r) * r  # ...and projects out the leaked challenge
        e *= 0.05 / np.max(np.abs(e))
        rows.append((verify_result(q, y + e, leaked, h.tau)[0], h.detect(q, y + e)[0]))
    known_pass = sum(a for a, _ in rows)
    fresh_caught = sum(b for _, b in rows)
    return {"config": h.config, "attack": "G orthogonal error", "variant": "challenge known to server",
            "level": "score-level simulation (educational)", "trials": trials,
            "accepted_by_leaked_challenge": known_pass, "rejected_by_fresh_challenge_k1": int(fresh_caught)}


def adaptive_reused_challenge(h, rng, trials=30, budget=20_000):
    """Attack G2: ONE challenge reused for every response, and the server sees accept/reject.

    The server wants +0.05 on document a, and offsets it with -c on document b, scanning c
    with step tau until a response is accepted: then r_a*0.05 - r_b*c ~ 0, and the same
    error passes the reused challenge forever. Fresh challenges reject it again.
    """
    rows = []
    for t in range(trials):
        i, q, y = h.honest(rng)
        (reused,) = prepare_audit_challenges(h.D, 1, h.binding).take(1)
        a, b = rng.choice(h.M, 2, replace=False)
        found, queries = None, 0
        grid = np.arange(-1.0, 1.0, h.tau)  # |r_a 0.05 / r_b| <= 1 unless |r_b| < 0.05|r_a|
        for c in grid[rng.permutation(len(grid))][:budget]:
            queries += 1
            e = np.zeros(h.M)
            e[a], e[b] = 0.05, -c
            if verify_result(q, y + e, reused, h.tau)[0]:
                found = e
                break
        reuse_rate = fresh_rate = None
        if found is not None:  # the server now adds `found` to its answers to 20 later queries
            later = [int(j) for j in rng.choice(len(h.Q), 20, replace=False)]
            reuse_rate = np.mean([verify_result(h.Q[j], h.D @ h.Q[j] + h.eta[j] + found, reused,
                                                h.tau)[0] for j in later])
            fresh_rate = np.mean([h.detect(h.Q[j], h.D @ h.Q[j] + h.eta[j] + found)[0] for j in later])
        rows.append({"config": h.config, "trial": t, "oracle_queries": queries, "found": found is not None,
                     "later_accepted_by_reused_challenge": reuse_rate,
                     "later_rejected_by_one_fresh_challenge": fresh_rate})
    return rows


def main() -> None:
    rng = np.random.default_rng(11)
    rows, g_rows, adaptive = [], [], []
    for method, d, M in CONFIGS:
        h = Harness(method, d, M)
        full = method in ("packed", "diagonal") and d == 256
        for a in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
            h.run("A single score", f"{a:g}", single(a), TRIALS, rng)
        if full:
            for count in (2, 5, 10, 50, 500):
                h.run("B several scores", f"{count} x 1e-3", several(count, 1e-3), 200, rng)
            h.run("C ranking", "promote rank 11-100 to first", promote_to_top, 300, rng)
            h.run("C ranking", "minimal entry into top 10", minimal_top10_entry, 300, rng)
            h.run("D permutation", "swap first with a random document", swap_first_with_random, 200, rng)
            h.run("D permutation", "swap ranks 1 and 2", swap_ranks_1_2, 200, rng)
            h.run("D permutation", "random permutation", full_permutation, 100, rng)
            h.run("E wrong database", "one document replaced", wrong_database(h, "replace-one"), 200, rng)
            for size in (1e-2, 1e-3, 1e-4):
                h.run("E wrong database", f"all vectors perturbed {size:g}",
                      wrong_database(h, "perturb-all", size), 100, rng)
            h.run("H replay", "honest answer to another query", replay(h), 200, rng)
            g_rows.append(orthogonal_known_challenge(h, rng))
            adaptive += adaptive_reused_challenge(h, rng)
            print(f"  {h.config} G: {g_rows[-1]}", flush=True)
        rows += h.rows
    write_csv("tampering_score_level", rows)
    write_csv("orthogonal_attack", g_rows)
    write_csv("adaptive_attack", adaptive)


if __name__ == "__main__":
    main()
