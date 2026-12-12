# Soundness and completeness of the randomized audit

This note states exactly what the randomized audit in `src/ciphersearch/verification/` guarantees, under which assumptions, and how the measurements compare. The construction is Freivalds' randomized check of a matrix product [Freivalds 1977; Thaler 2022, ch. 2], applied to a matrix-vector product and adapted to approximate real arithmetic. The check is standard. What this note adds is a derivation of its acceptance probabilities for CKKS outputs and a test of those derivations against measurements.

## 1. Setting

| Symbol | Meaning |
|---|---|
| D ∈ ℝ^(M×d) | normalized document matrix (trusted, committed) |
| q ∈ ℝ^d | normalized query (known only to the client) |
| y ∈ ℝ^M | scores the client decrypts from the server's reply |
| e = y − Dq | total error: honest CKKS error η plus any tampering |
| r ∈ (−1,1)^M | secret challenge |
| w = rᵀD ∈ ℝ^d | preprocessed vector, computed offline |
| ρ = rᵀy − w·q | residual |
| τ | tolerance |

**Protocol.** The steps are:

1. **Offline, trusted.** Draw a 32-byte seed from `os.urandom`. Derive r from it with SHAKE-256 (FIPS 202) and store (seed, w).
2. **Online.** Validate the structure of the reply: number of ciphertexts, number of scores, finite values, every |y_i| ≤ 1.001. Then, for k unused challenges, accept only if every |ρ| ≤ τ. Mark each challenge consumed before it is used, and never send r, w or ρ anywhere.

**Challenge distribution.** Each r_i is uniform on the grid G = {(2u + 1 − 2^53)/2^53 : u = 0, …, 2^53 − 1}:

- G has 2^53 points.
- Its spacing is 2^−52, and every point has probability 2^−53.
- It is symmetric about 0, so E[r_i] = 0.
- Every point is exactly representable in float64 (`expand_challenge`, checked by `tests/test_challenge_pool.py`).

**Pseudorandomness (added in v3 review, 2026-12-11).** The probability statements below treat the r_i as independent and uniform on G. The implementation expands a 32-byte seed with SHAKE-256, so the bounds hold for the real protocol only under the standard assumption that SHAKE-256 output is computationally indistinguishable from uniform (a PRG/XOF assumption). The derivations themselves were re-checked in the v3 review and no error was found.

**Cost.** Online: generating r costs O(M), and computing rᵀy and w·q costs O(M + d), so k challenges cost O(k(M + d)) in total. Offline: computing w = rᵀD costs O(Md) per challenge and needs the true D. Without trusted preprocessing (or a proof system), the client cannot obtain w.

## 2. The identity (exact arithmetic)

rᵀ(Dq) = Σ_i r_i Σ_j D_ij q_j = Σ_j (Σ_i r_i D_ij) q_j = (rᵀD) q = w·q.

This uses only associativity and distributivity. Hence ρ = rᵀy − rᵀDq = rᵀe. An honest computation in exact arithmetic has e = 0, so ρ = 0 for every r.

**Example (also in the learning guide).** Take D = [[1,2],[3,4],[5,6]], q = (2,3) and r = (2,1,3):

- The correct scores are y = (8, 18, 28). Then rᵀy = 118 and w = (20, 26), so w·q = 118. The check passes.
- A cheating server returns y′ = (8, 20, 28). Then rᵀy′ = 120 ≠ 118, so the check fails.
- The error e = (1, −2, 0) satisfies rᵀe = 0, so y = Dq + e passes this particular r even though it is wrong. A single fixed challenge cannot catch every error.

## 3. Completeness: honest CKKS results pass

**Assumption H (error model).** The honest error η satisfies ‖η‖₂ ≤ B. It is also *independent of r*, which holds because the server never sees r, w or ρ.

**Claim.** Under H, Pr[|rᵀη| > B·√(2 ln(2/δ))] ≤ δ.

**Proof.** Fix η. The terms X_i = r_i η_i are independent, have mean 0 (because r_i is symmetric), and lie in [−|η_i|, |η_i|]. Hoeffding's inequality [Hoeffding 1963] gives

Pr[|Σ X_i| ≥ t] ≤ 2 exp(−2t² / Σ_i (2|η_i|)²) = 2 exp(−t² / (2‖η‖₂²)).

Setting t = ‖η‖₂·√(2 ln(2/δ)) makes the right-hand side δ. Since ‖η‖₂ ≤ B, the threshold B·√(2 ln(2/δ)) is at least as large. ∎

**Floating point.** The client computes ρ̂ in float64, not ρ. Use Higham's dot-product bound |fl(xᵀy) − xᵀy| ≤ γ_n |x|ᵀ|y|, with γ_n = nu/(1 − nu) and u = 2^−53 [Higham 2002, §3.1]. Add the rounding already inside w (computed offline in float64) and the final subtraction. With unit-norm rows, a unit-norm q, |r_i| < 1 and |y_i| ≤ s = 1.001:

|ρ̂ − ρ| ≤ ε_fp = (γ_M·s + γ_M + γ_d + u(s + 1))·M·(1 + γ_M)(1 + γ_d).

| M, d | ε_fp |
|---|---|
| 1,000, 256 | 2.5 × 10^−10 |
| 5,000, 256 | 5.7 × 10^−9 |
| 10,000, 768 | 2.3 × 10^−8 |

Every value in this table is more than 1,000 times smaller than any τ used here. `fp_error_bound` implements the formula.

**Tolerance used.** τ = √M · σ̂ · √(2 ln(2/δ)) + ε_fp. Here δ = 2^−30, so √(2 ln(2/δ)) = 6.56. The error level σ̂ was fixed by a rule written down before any data existed: σ̂ = 2 × the largest per-score RMS error seen on *calibration* queries, under key sets 0–2 (`configs/audit.json`):

| Method | σ̂ | τ at M = 5,000 | τ at M = 1,000 |
|---|---|---|---|
| diagonal | 1.28 × 10^−7 | 5.9 × 10^−5 | 2.6 × 10^−5 |
| packed | 6.64 × 10^−7 | 3.1 × 10^−4 | 1.4 × 10^−4 |
| naive | 4.77 × 10^−6 | 2.2 × 10^−3 | 9.9 × 10^−4 |

**Measured** (`results/verification/raw/honest_audit.csv`, held-out evaluation queries, fresh key sets 3–5, 200 fresh challenges per query):

| Configuration | Checks | Rejected | Largest \|ρ\|/τ | Std of ρ/‖η‖₂ (theory 1/√3 = 0.577) |
|---|---|---|---|---|
| diagonal, d = 256, M = 5,000 | 24,000 | 0 | 0.16 | 0.578 |
| packed, d = 256, M = 5,000 | 12,000 | 0 | 0.61 | 0.580 |
| naive, d = 256, M = 1,000 | 6,000 | 0 | 0.07 | 0.572 |
| diagonal, d = 768, M = 5,000 | 12,000 | 0 | 0.19 | 0.577 |

No honest result was rejected in 54,000 checks. The 95% upper confidence bound on the false-rejection rate is 3.2 × 10^−4 for the packed configuration; a count of zero cannot demonstrate δ = 10^−9. The measured spread of ρ/‖η‖₂ matches Var(r_i) = 1/3, as independence predicts.

**A violated assumption.** Key set 3 gave packed errors with RMS 1.24 × 10^−6, which is 3.7 times the largest calibration value and 1.9 times σ̂. For those 20 evaluation queries ‖η‖₂ > B, so Assumption H was false and the Hoeffding guarantee did not apply.

Nothing was rejected anyway, because Hoeffding is conservative: the largest residual reached 0.61τ. The extra error is not a constant offset (subtracting each query's mean leaves an RMS of 1.20 × 10^−6). Its cause was not investigated.

Naive search behaves differently. Its error is almost entirely a constant offset whose size depends on the key set (0.34 to 2.4 × 10^−6), consistent with the slot-0 effect in the main report, §6.1.

**Lesson.** Three calibration key sets were not enough to bound the honest error. This is an empirical model, not a proven CKKS error bound, and should be calibrated over many more key sets before anyone relies on it.

## 4. Soundness: one challenge

**Assumption S.** The error e is fixed independently of r. This holds when the challenge is fresh and secret: it was generated after (or independently of) everything the server saw and was never transmitted. The bound is stated for the total error e, which includes the honest η.

**Claim.** For any nonzero e,

Pr_r[accept] = Pr[|ρ̂| ≤ τ] ≤ min(1, (τ + ε_fp)/‖e‖∞ + 2^−53).

**Proof.**

1. Since |ρ̂ − rᵀe| ≤ ε_fp, accepting implies |rᵀe| ≤ τ′ := τ + ε_fp.
2. Let j be an index with |e_j| = ‖e‖∞ > 0. Condition on all coordinates of r except r_j, and write c = Σ_{i≠j} r_i e_i. Then rᵀe = r_j e_j + c.
3. Acceptance requires r_j to lie in the interval [(−τ′ − c)/e_j, (τ′ − c)/e_j], whose length is L = 2τ′/|e_j|.
4. *Ideal continuous model*, r_j uniform on [−1, 1] with density 1/2: the probability is at most L/2 = τ′/|e_j|.
5. *Actual grid*: an interval of length L contains at most L·2^52 + 1 grid points, each of probability 2^−53. So the probability is at most L/2 + 2^−53 = τ′/|e_j| + 2^−53.
6. The bound holds for every value of c, so it holds unconditionally. ∎

The bound is *tight* when e has a single nonzero entry and the interval lies inside (−1, 1). The measurements agree. With 6,000 to 24,000 checks per configuration (`tolerance_policies.csv`), corrupting one score by a gave:

| Configuration | a | Measured detection | Bound 1 − τ/a |
|---|---|---|---|
| diagonal | 10^−3 | 0.9415 | 0.9409 |
| diagonal | 10^−4 | 0.412 | 0.409 |
| packed | 10^−3 | 0.693 | 0.692 |
| naive | 10^−2 | 0.905 | 0.901 |

At 400 trials per point (Figure D), sampling noise puts a few points up to 1.6 standard errors on either side of the bound.

**What the bound does not give.** It does not give negligible soundness error. For ‖e‖∞ ≤ τ it says nothing, and indeed such errors are accepted most of the time: a 10^−4 corruption is never detected under packed search, where τ = 3.1 × 10^−4. That is a design limit, not bad luck. The audit cannot tell tampering apart from CKKS noise of the same size.

**Contrast with exact arithmetic.** Over a finite field F_p, with r uniform in F_p^M, a nonzero e satisfies rᵀe = 0 with probability exactly 1/p (Schwartz–Zippel for a degree-1 polynomial), whatever the size of e. That clean bound does *not* transfer to CKKS:

- CKKS outputs are approximate, so the check needs a tolerance.
- Once there is a tolerance, the soundness error depends on ‖e‖∞/τ rather than on 1/p.

## 5. Soundness: k independent challenges

Let the response's error e be fixed independently of r^(1), …, r^(k), which are mutually independent. Then the events "challenge t accepts" are independent given e, so

Pr[all k accept] = Π_t Pr[challenge t accepts] ≤ ((τ + ε_fp)/‖e‖∞ + 2^−53)^k.

The multiplication is valid only because:

- the same e is tested by every challenge;
- the challenges are independent of each other and of e;
- no challenge is reused across responses.

The measurements follow the product rule. For example, diagonal search with a = 10^−4 gives 39% detection at k = 1 and 88.5% at k = 4, and 1 − (1 − 0.39)^4 = 0.86.

**Adaptivity.** The server may see how the client behaves after each reply, for instance whether it re-keys. A consumed challenge is never used again, so whatever the server learns about past challenges says nothing about the next fresh one, and Assumption S still holds for every new response. Two caveats:

- Side channels that leak a fresh challenge are outside this analysis. One mitigation is in place: the implementation evaluates all k challenges with no early exit.
- The guarantee is per response: it covers each response separately, not a sequence of them.

## 6. Why fresh, secret challenges are necessary (measured)

- **Known challenge (Attack G, score-level simulation).** Given r, project any intended change onto r⊥. The result e = v − (rᵀv/rᵀr)·r has rᵀe = 0, and here it was scaled to ‖e‖∞ = 0.05. It passed the leaked challenge in 400/400 trials. A fresh challenge rejected it in 399/400, consistent with the bound of 0.6% acceptance.
- **Reused challenge with accept/reject feedback (adaptive, score-level simulation).** The server tried e = 0.05·e_a − c·e_b, scanning c in steps of τ until a reply was accepted. This succeeded in 58 of 60 trials, after a median of 719 probes for packed and 3,608 for diagonal (a smaller τ needs a finer scan). Afterwards the same e passed the reused challenge 97–98% of the time on later queries. Fresh challenges rejected it 100% of the time.

Reusing a fixed challenge against an adaptive server is therefore insecure. This is the reason for the single-use pool and the ledger.

## 7. Deterministic tolerances (for comparison)

These bounds need no independence assumption, but they are much looser:

- **Cauchy–Schwarz:** |rᵀη| ≤ ‖r‖₂‖η‖₂, giving τ = ‖r‖₂·B ≈ √(M/3)·B.
- **Hölder (ℓ1):** |rᵀη| ≤ ‖r‖₁‖η‖∞, giving τ = ‖r‖₁·ε∞ ≈ (M/2)·ε∞.

| Policy (packed, M = 5,000) | Median τ | Honest false rejection | Detection, a = 10^−3, k = 1 | Detection, a = 10^−2, k = 1 |
|---|---|---|---|---|
| Hoeffding (default) | 3.1 × 10^−4 | 0 | 0.69 | 0.97 |
| Cauchy–Schwarz | 1.9 × 10^−3 | 0 | 0.00 | 0.81 |
| ℓ1 worst case | 7.8 × 10^−3 | 0 | 0.00 | 0.21 |

The worst-case thresholds catch only corruptions roughly 6 to 25 times larger. The default buys sensitivity at the price of the independence assumption, which holds as long as challenges stay secret.

## 8. What the corruption sizes mean for search

Promoting a document ranked 11th to 100th up to first place changes its score by about 0.11. That was detected in 99.7% of cases with one challenge and 100% with four. The weak spot is the *smallest* change that pushes the 11th document into the top 10: a median of 1.4 × 10^−3 to 1.8 × 10^−3. It was detected with four challenges in 77% of cases for packed and 97% for diagonal. A tighter error model (lower τ) or more challenges would narrow this gap. Errors below τ remain undetectable.

## 9. What the audit is not

| Property | Does the audit have it? | Why |
|---|---|---|
| Completeness | Yes, with probability ≥ 1 − δ per challenge | Only if Assumption H holds, which is an empirical model |
| Soundness | Per response: Pr[accept] ≤ ((τ + ε_fp)/‖e‖∞ + 2^−53)^k | Only for errors fixed independently of fresh secret challenges; nothing at all for ‖e‖∞ ≤ τ |
| Negligible soundness error | No | Errors below the noise floor are accepted |
| Public verifiability | No | Verifying needs the secret (seed, w); revealing them breaks soundness (§6) |
| Zero knowledge | Not applicable | There is no proof. The verifier simply computes on data it already has |
| Succinctness | Partly | Online work is O(M + d) instead of O(Md), and state is 32 + 8d bytes per challenge; the client still downloads all M scores |
| SNARK or argument system | No | No prover message, no knowledge soundness |
| Security against chosen ciphertexts | No | CKKS is not CCA-secure. Mitigation: re-key after any rejection |

## References

- R. Freivalds. Probabilistic machines can use less running time. *Information Processing 77 (IFIP Congress)*, pp. 839–842, North-Holland, 1977.
- W. Hoeffding. Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association* 58(301):13–30, 1963.
- N. J. Higham. *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM, 2002.
- J. Thaler. *Proofs, Arguments, and Zero-Knowledge*. Foundations and Trends in Privacy and Security 4(2–4), 2022.
- NIST FIPS 202. *SHA-3 Standard: Permutation-Based Hash and Extendable-Output Functions*, 2015.
