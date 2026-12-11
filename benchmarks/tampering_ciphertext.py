"""RQ6, detection on REAL ciphertexts: a malicious server tampers with actual CKKS results.

FiQA, 5,000 documents, d = 256, packed and diagonal methods. The "server" side uses only
public material (rotation keys, documents, ciphertexts; ciphersearch.security.adversary).
The client decrypts, checks structure, then audits with 4 fresh secret challenges.

A real server cannot see scores, so it cannot aim at "the 11th document": the promotion
attack adds a fixed amount to a fixed document chosen by the attacker (a "sponsor").
"""

from __future__ import annotations

import numpy as np
from common import ROOT  # noqa: F401  (pins BLAS threads)
from verification_common import label, load_honest, tolerances, wilson, write_csv

from ciphersearch.ckks_backend import Evaluation
from ciphersearch.client import ClientCrypto
from ciphersearch.config import load_config
from ciphersearch.methods import METHODS
from ciphersearch.security.adversary import add_to_scores, drop_last, modified_database, swap
from ciphersearch.verification import (AuditBinding, MalformedResponse, prepare_audit_challenges,
                                       validate_scores, verify_result)

PLAN = {"diagonal": 20, "packed": 5}  # trials per variant (packed queries take ~1.4 s)


def main() -> None:
    params = load_config(ROOT / "configs" / "default.yaml")["ckks"]
    rng = np.random.default_rng(23)  # SIMULATION seed: query choice, sponsor document, database edits
    rows = []
    for method, trials in PLAN.items():
        D, Q, eta, split, _ = load_honest(method, 256, 5000)
        Q = Q[split == "evaluation"]
        M, d = D.shape
        tau = tolerances()[method].threshold(M, d)
        binding = AuditBinding("00" * 32, d, M)
        crypto, other = ClientCrypto(params), ClientCrypto(params)
        m = METHODS[method]
        ev = Evaluation(params, crypto.galois_keys(m.rotation_steps(d, params.slots)))
        index = m.index(ev, D)
        index.precompute()

        def evaluate(q, idx=index):
            return list(idx.evaluate(crypto.encrypt_query(q)))

        def client_side(q, cts, key=crypto):
            """(mechanism that rejected or 'accepted', rejected by k=1, rejected by k=4, scores)."""
            try:
                scores = m.extract((key.decrypt(c) for c in cts), M, d, params.slots)
                scores = validate_scores(scores, M)
            except (ValueError, MalformedResponse):
                return "structure", True, True, None
            recs = prepare_audit_challenges(D, 4, binding).take(4)
            failed = [not verify_result(q, scores, r, tau)[0] for r in recs]
            return ("audit" if any(failed) else "accepted"), failed[0], any(failed), scores

        def record(attack, variant, outcomes, changes, top10_changed=None):
            k1 = sum(o[1] for o in outcomes)
            k4 = sum(o[2] for o in outcomes)
            lo, hi = wilson(k4, len(outcomes))
            rows.append({"config": label(method, d, M), "attack": attack, "variant": variant,
                         "level": "ciphertext-level (real CKKS)", "trials": len(outcomes),
                         "rejected_by_structure": sum(o[0] == "structure" for o in outcomes),
                         "detected_k1": k1, "detected_k4": k4, "detection_rate_k4": k4 / len(outcomes),
                         "ci_low_k4": lo, "ci_high_k4": hi, "tau": tau,
                         "median_linf_change": float(np.median(changes)) if changes else float("nan"),
                         "top10_changed": top10_changed})
            print(f"  {method} {attack}/{variant}: k1 {k1}/{len(outcomes)}, k4 {k4}/{len(outcomes)}", flush=True)

        honest_out, cache = [], []
        for qi in rng.choice(len(Q), trials, replace=False):  # distinct queries, so a replay is wrong
            q = Q[qi]
            cts = evaluate(q)
            cache.append((q, cts))
            honest_out.append(client_side(q, cts))
        record("honest", "no tampering (false rejection)", honest_out, [0.0])

        sponsor = int(rng.integers(M))
        for delta in (1e-1, 1e-2, 1e-3, 1e-4):
            outs, changes, moved = [], [], 0
            for q, cts in cache:
                bad = add_to_scores(ev, cts, method, {sponsor: delta}, d)
                o = client_side(q, bad)
                outs.append(o)
                if o[3] is not None:
                    honest_scores = client_side(q, cts)[3]
                    changes.append(np.max(np.abs(o[3] - honest_scores)))
                    moved += set(np.argsort(-o[3])[:10]) != set(np.argsort(-honest_scores)[:10])
            record("C promote (add_plain)", f"+{delta:g} to one fixed document", outs, changes, moved)

        record("F omission", "last ciphertext dropped", [client_side(q, drop_last(c)) for q, c in cache], [])
        if len(cache[0][1]) > 1:
            record("D permutation", "result ciphertexts 0 and 1 swapped",
                   [client_side(q, swap(c, 0, 1)) for q, c in cache], [])
        record("H replay", "previous query's answer", [client_side(cache[i][0], cache[i - 1][1])
                                                       for i in range(1, len(cache))], [])
        record("H wrong key", "answer decrypted under another session's key",
               [client_side(q, c, other) for q, c in cache], [])
        for kind in ("replace-one", "perturb-all", "shift"):
            tampered = modified_database(D, kind, rng)
            idx = m.index(ev, tampered)
            idx.precompute()
            outs = [client_side(q, evaluate(q, idx)) for q, _ in cache]
            record("E wrong database", kind, outs, [float(np.max(np.abs((tampered - D) @ q))) for q, _ in cache])
    write_csv("tampering_ciphertext_level", rows)


if __name__ == "__main__":
    main()
