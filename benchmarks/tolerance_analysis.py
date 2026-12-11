"""RQ6, tolerance: calibrate on CALIBRATION queries, then measure on EVALUATION queries.

Pre-registered rule (written in tolerance.py before any data existed):
    error_rms[method] = 2 x (largest per-score RMS CKKS error over that method's calibration queries)
    tau = sqrt(M) * error_rms * sqrt(2 ln(2/delta)) + fp bound,  delta = 2^-30

Outputs (results/verification/raw/):
  configs/audit.json            calibrated tolerance model (the client's configuration)
  honest_audit.csv              honest false rejections on evaluation queries, per config
  tolerance_sweep.csv           false rejection vs false acceptance as tau varies (Fig. E)
  tolerance_policies.csv        Hoeffding (default) vs Cauchy-Schwarz vs l1 thresholds
  honest_residuals.npz          residual / tau samples for the histogram

Every check uses a fresh secret challenge (os.urandom + SHAKE-256) and the real audit
code path: residual = r^T y - w.q with w = r^T D precomputed. Corruptions in the sweep are
score-level SIMULATIONS (added to honest decrypted CKKS scores), labeled as such.
"""

from __future__ import annotations

import json

import numpy as np
from verification_common import (AUDIT_CONFIG, CONFIGS, RAW, label, load_honest, wilson,
                                 write_csv)

from ciphersearch.verification import (AuditBinding, ToleranceModel, calibrate_error_rms,
                                       prepare_audit_challenges, verify_result)

CHALLENGES_PER_QUERY = 200
DELTA, SAFETY = 2.0**-30, 2.0


def calibrate() -> dict:
    per_method: dict[str, dict] = {}
    for method, d, M in CONFIGS:
        D, Q, eta, split, keyset = load_honest(method, d, M)
        cal = [e for e, s in zip(eta, split) if s == "calibration"]
        entry = per_method.setdefault(method, {"errors": [], "configs": []})
        entry["errors"] += cal
        entry["configs"].append(label(method, d, M))
    out = {"delta": DELTA, "safety": SAFETY,
           "rule": "error_rms = safety x max per-score RMS on calibration queries (key sets 0-2)",
           "source": "benchmarks/tolerance_analysis.py on results/verification/raw/honest_*.npz",
           "methods": {}}
    for method, entry in per_method.items():
        rms = [float(np.sqrt(np.mean(e**2))) for e in entry["errors"]]
        out["methods"][method] = {
            "error_rms": calibrate_error_rms(entry["errors"], SAFETY),
            "calibration_max_rms": max(rms), "calibration_median_rms": float(np.median(rms)),
            "calibration_max_abs": float(max(np.abs(e).max() for e in entry["errors"])),
            "calibration_queries": len(rms), "configs": entry["configs"]}
    AUDIT_CONFIG.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {AUDIT_CONFIG}")
    return out


def main() -> None:
    cfg = calibrate()
    rng = np.random.default_rng(7)  # SIMULATION seed: corruption positions and signs only
    honest_rows, sweep_rows, policy_rows, samples = [], [], [], {}
    multipliers = np.logspace(-1.5, 1.5, 31)
    for method, d, M in CONFIGS:
        D, Q, eta, split, keyset = load_honest(method, d, M)
        model = ToleranceModel(cfg["methods"][method]["error_rms"], DELTA)
        tau = model.threshold(M, d)
        B = model.error_norm_bound(M)
        eps_inf = SAFETY * cfg["methods"][method]["calibration_max_abs"]
        binding = AuditBinding("00" * 32, d, M)
        residuals, norms, cs_thr, l1_thr, corrupted = [], [], [], [], {a: [] for a in (1e-4, 1e-3, 1e-2)}
        violations = 0
        for q, e, s in zip(Q, eta, split):
            if s != "evaluation":
                continue
            y = D @ q + e
            violations += np.linalg.norm(e) > B
            for rec in prepare_audit_challenges(D, CHALLENGES_PER_QUERY, binding).take(CHALLENGES_PER_QUERY):
                _, rho = verify_result(q, y, rec, tau)
                r = rec.challenge(M)
                residuals.append(rho)
                norms.append(np.linalg.norm(e))
                cs_thr.append(np.linalg.norm(r) * B)
                l1_thr.append(np.abs(r).sum() * eps_inf)
                j, sign = rng.integers(M), rng.choice([-1, 1])
                for a in corrupted:  # same challenge, error a at one random position
                    corrupted[a].append(rho + sign * a * r[j])
        residuals, norms = np.array(residuals), np.array(norms)
        n, rejected = len(residuals), int(np.sum(np.abs(residuals) > tau))
        lo, hi = wilson(rejected, n)
        n_eval = int(np.sum(split == "evaluation"))
        honest_rows.append({
            "config": label(method, d, M), "method": method, "dimension": d, "documents": M,
            "evaluation_queries": n_eval, "checks": n, "tau": tau, "error_rms_model": model.error_rms,
            "rejected": rejected, "false_rejection_rate": rejected / n, "frr_ci_low": lo, "frr_ci_high": hi,
            "max_abs_residual_over_tau": float(np.max(np.abs(residuals)) / tau),
            "p99_abs_residual_over_tau": float(np.quantile(np.abs(residuals), 0.99) / tau),
            "queries_violating_error_model": int(violations),
            "eval_max_rms": float(max(np.sqrt(np.mean(e**2)) for e, s in zip(eta, split) if s == "evaluation")),
            "normalized_residual_std": float(np.std(residuals / norms)), "theory_std": 1 / np.sqrt(3)})
        samples[label(method, d, M)] = residuals / tau
        print(f"{label(method, d, M)}: tau {tau:.2e}, honest rejections {rejected}/{n}, "
              f"max |rho|/tau {np.max(np.abs(residuals)) / tau:.3f}, model violations {violations}/{n_eval}")

        for m in multipliers:
            t = m * tau
            row = {"config": label(method, d, M), "tau_multiplier": m, "tau": t,
                   "false_rejection_rate": float(np.mean(np.abs(residuals) > t))}
            for a, vals in corrupted.items():
                row[f"false_acceptance_single_{a:g}"] = float(np.mean(np.abs(vals) <= t))
            sweep_rows.append(row)
        for name, thr in (("hoeffding (default)", np.full(n, tau)), ("cauchy-schwarz", np.array(cs_thr)),
                          ("l1 / worst case", np.array(l1_thr))):
            row = {"config": label(method, d, M), "policy": name, "median_tau": float(np.median(thr)),
                   "false_rejection_rate": float(np.mean(np.abs(residuals) > thr))}
            for a, vals in corrupted.items():
                row[f"detection_single_{a:g}_k1"] = float(np.mean(np.abs(vals) > thr))
            policy_rows.append(row)
    write_csv("honest_audit", honest_rows)
    write_csv("tolerance_sweep", sweep_rows)
    write_csv("tolerance_policies", policy_rows)
    np.savez(RAW / "honest_residuals.npz", **samples)


if __name__ == "__main__":
    main()
