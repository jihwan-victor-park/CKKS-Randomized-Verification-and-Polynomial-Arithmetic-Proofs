# Optional experiment: a SNARK for one negacyclic polynomial multiplication (RQ8)

**Scope, first.** This directory proves *one* multiplication in R_Q = Z_Q[X]/(X^N + 1) with toy parameters (N ≤ 1024, a single 17-bit or 32-bit prime Q). It does **not** prove a CKKS search, a SEAL ciphertext, rescaling, rotation or key switching. It does not verify anything the CipherSearch server produced. The Groth16 setup is a single-party development setup, so whoever runs the benchmark could forge proofs. None of the parameters here are CKKS security parameters.

It exists for two reasons. First, to show what it takes to prove arithmetic modulo Q inside a SNARK whose native field is a different, much larger prime. Second, to measure how far a direct circuit is from the size of the real computation.

## The statement

Public: a, b, c ∈ Z_Q^N (coefficient vectors). Private: quotients quot_0, …, quot_{N−1}. The circuit is satisfiable if and only if c = a · b in R_Q, with every coefficient in its canonical range [0, Q).

Because X^N = −1, the term a_i b_j X^{i+j} with i + j ≥ N wraps around with a minus sign:

    c_k = Σ_{i+j=k} a_i b_j − Σ_{i+j=k+N} a_i b_j  (mod Q)

Lecture example (Q = 17, N = 2): (1 + 2X)(3 + X) = 3 + 7X + 2X² = 3 + 7X − 2 = **1 + 7X**. Dropping the wrapped term would give 3 + 7X, and the circuit rejects that (`TestLectureExample`).

## Why not just write `a*b == c` in the circuit

Groth16 on BN254 checks equations modulo the scalar field prime r ≈ 2^254, not modulo Q. An equation that holds mod r tells you nothing about the same numbers mod Q. The circuit therefore turns "mod Q" into an equation over the integers, and keeps both sides small enough that "equal mod r" implies "equal as integers":

1. **Range checks.** For every a_i, b_i and c_k: decompose x into `CoeffBits` bits *and* decompose Q − 1 − x into `CoeffBits` bits. Together these force 0 ≤ x ≤ Q − 1 as integers. If x ≥ Q, the field element Q − 1 − x is r − (x − Q + 1), which needs about 254 bits, so its decomposition fails. One decomposition alone is not enough when Q is not a power of two. For example, with Q = 65537 = 2^16 + 1, any x < 2^17 passes the first check, including x = Q + 5.
2. **Signed sum with an offset.** S_k (the signed sum above) can be negative. The integer Off = Q · ⌈(N−1)(Q−1)² / Q⌉ is a multiple of Q and at least the most negative possible S_k, so T_k = S_k + Off lies in [0, N(Q−1)² + Off] and T_k ≡ S_k (mod Q).
3. **Integer division.** The prover supplies quot_k, range-checked to `QuotBits` bits, and the circuit asserts T_k = quot_k · Q + c_k.
4. **No wraparound.** `NewParams` computes max T and max (quot · Q + c) and refuses any (N, Q) where either reaches r (`TestRefusesFieldOverflow`). Below r, the field equation is an integer equation. With 0 ≤ c_k < Q, c_k is then exactly T_k mod Q = S_k mod Q.

Cost: N² multiplication constraints for the products a_i b_j (the sums are linear and free in R1CS), plus about 2 · CoeffBits constraints for each of the 3N range-checked coefficients and QuotBits for each quotient.

## A second circuit: hiding the plaintext

`CtPtMul` proves (d0, d1) = (c0 · p, c1 · p): one RNS limb of the ciphertext-times-plaintext product that CipherSearch's server computes for every packed database block. The plaintext polynomial p is a **private** witness. The public statement contains C = MiMC(salt, p_0, …, p_{N−1}). Groth16 is zero-knowledge, so the proof reveals nothing about p beyond the statement. Two caveats:

- Binding rests on MiMC acting as a collision-resistant hash, which is a heuristic assumption. Hiding rests on the random salt.
- C is only meaningful if the client obtained it from a trusted source. It has the same status as the Merkle root in the main project.

## Tests (`go test ./...`)

| Test | What it shows |
|---|---|
| `TestLectureExample` | 1 + 7X accepted; the cyclic/plain answer 3 + 7X rejected |
| `TestCrossCheckReference` | 25 vectors from `reference.py` (both Q, N = 1 to 32, random and all-(Q−1) inputs, plus the Q = 17 example): identical c, quotients and bounds in Go and Python, and the circuit accepts them |
| `TestRejects` (both Q) | wrong output; wrong output with a quotient re-solved in F_r; wrong input; bad quotient; **unreduced output c + Q with quot − 1** (the equation still holds, only the range check rejects it); unreduced input a + Q; **field-negative output** (c_k := S_k mod r with quot = Off/Q, which satisfies the equation in F_r) |
| `TestNegativeWrapDeterministic` | X · X = −1: the honest answer is c_0 = Q − 1, and the field element −1 is rejected |
| `TestBoundaryMaxCoefficients` | all coefficients Q − 1 (the largest |S_k|) accepted for N up to 64 |
| `TestRefusesFieldOverflow` | Q = 2^127 refused, because (Q−1)² exceeds r |
| `TestGroth16RoundTrip` | real proof verifies; the same proof against an altered output, an altered input, or swapped a and b fails; the prover cannot produce a proof for a wrong output |
| `TestCtPtMul` | honest accepted; wrong salt, a different plaintext under the original commitment, and a wrong output all rejected |
| `TestAssertHarness` | gnark's own `ProverSucceeded` / `ProverFailed` checks |

Each negative case was checked to fail for the intended reason: range-check failures for unreduced and field-negative values, equality failures for wrong products (`go test -v -run TestRejects`). Python reference: `pytest experiments/polynomial_proof/tests` (29 tests).

## Results

`results/snark_bench.csv`, one process per configuration, 5 proofs each, all verified. Machine: Apple M6, 16 GB, Go 1.27.4, gnark v0.16.5, BN254. Figure G: `results/verification/figures/figG_snark.png`.

| Circuit | N | Q bits | R1CS constraints | Setup | Prove (median) | Verify | Proving key | Peak memory |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| c = a·b | 16 | 32 | 4,048 | 0.13 s | 5.7 ms | 0.68 ms | 0.74 MB | 23 MB |
| c = a·b | 64 | 32 | 19,392 | 0.57 s | 25 ms | 0.61 ms | 3.7 MB | 73 MB |
| c = a·b | 256 | 32 | 127,232 | 2.6 s | 95 ms | 0.68 ms | 18 MB | 255 MB |
| c = a·b | 1024 | 32 | 1,300,480 | 23.5 s | 1.35 s | 1.05 ms | 176 MB | 2,375 MB |
| (c0·p, c1·p), p private | 256 | 32 | 322,490 | 8.1 s | 583 ms | 0.85 ms | 55 MB | 893 MB |

- The proof is 164 bytes in every configuration.
- Verification is three pairings plus a multi-scalar multiplication over the public inputs. It grows from 0.6 to 1.0 ms only because a, b and c (3N numbers) are all public inputs. Hashing them into one public commitment would make verification nearly constant, but the verifier would then have to trust or compute that hash.
- At N = 1024, the N² product constraints are 81% of the 1.30M total. The quadratic term dominates from N ≈ 256 on.
- Setup takes 11 to 27 times as long as one proof (median 19×) and runs once per circuit, i.e. per (N, Q).

## How far this is from proving CipherSearch (estimate, not measured)

SEAL uses N = 8192. Scaling the measured N = 1024 circuit by the N² term (×64) suggests about 83 million constraints for **one** 8192-coefficient product modulo **one** prime, with a proving key of about 11 GB. That is beyond this 16 GB laptop, so it was not run (the brief advises against benchmarking N = 8192 through a quadratic circuit).

A diagonal-method query at d = 256 and M = 5,000 performs 512 ciphertext–plaintext multiplications and 45 rotations (`packing.theoretical_counts`). At the top level, with three RNS limbs, that is at least 3,072 such products, plus key switching, rescaling and the CKKS encoding.

A practical system would need:
- NTT-based circuits (O(N log N));
- RNS-aware arithmetic;
- proof systems designed for this setting (Rinocchio, Fiore–Gennaro–Pastro, and the CKKS-specific line of work cited in `report/verification_extension.md`);
- a way to tie the proof to the exact ciphertexts the client sent and received.

## Reproduce

```bash
cd experiments/polynomial_proof/circuits
GOPROXY=off GOFLAGS=-mod=mod go test ./...            # builds from the local module cache
cd ../../..
.venv/bin/python experiments/polynomial_proof/scripts/make_vectors.py   # regenerate cross-check vectors
.venv/bin/python -m pytest experiments/polynomial_proof/tests
.venv/bin/python experiments/polynomial_proof/scripts/run_snark_bench.py   # about 2 minutes
```

`go.mod` pins the gnark versions that were already in the module cache (the same as `~/zkcapital`). Nothing was downloaded. `results/other_runs/` holds a two-repetition smoke run made while testing the script. It is not used anywhere.

## Files

- `reference.py`: exact Python reference (schoolbook product, signed sums, bounds, witness).
- `circuits/polymul.go`: parameters and bounds, range check, the `PolyMul` and `CtPtMul` circuits.
- `circuits/witness.go`: native witness, MiMC commitment, random inputs from `crypto/rand`.
- `circuits/polymul_test.go`: the tests above.
- `circuits/cmd/bench`: measures one configuration.
- `scripts/run_snark_bench.py`: runs the sweep.
- `scripts/make_vectors.py`: writes the cross-check vectors (fixed seed, labelled as test data).
