# CipherSearch v2: cryptographic verification extension (plan)

Branch `cryptographic-verification`, created from `main` at `c62bb0f`. Written 2026-12-11 before any v2 code.

## Starting state (verified, not copied from the earlier summary)

- `pytest`: 109 passed, 0 failed (5.1 s).
- Machine: MacBook Pro `Mac18,1`, Apple M6 (12 cores: 2 super, 4 performance, 6 efficiency), 16 GB, macOS 27.2.1. Python 3.11.17, TenSEAL 0.3.18 (Microsoft SEAL), NumPy 2.4.6. Go 1.27.4 with gnark v0.16.5 already in the module cache.
- CKKS: N = 8192, primes [60, 40, 40, 60], scale 2^40, SEAL's 128-bit check enforced (`ckks_backend.Evaluation`).
- Earlier headline numbers checked against `results/summaries/`: packed is 16.0x faster than naive at d = 256 and 1,000 documents (270 ms vs 4.32 s). Going from naive at d = 768 (5.31 s) to packed at d = 256 (0.270 s) is the "5.3 s to 0.27 s" claim. Diagonal takes 40 ms at d = 256. nDCG@10 drops from 0.588 to 0.559 (5.0%) going from 768 to 256 dimensions. Minimum top-10 agreement is 1.0 in every correctness run. All confirmed.

## What is reused

| Existing piece | Used for |
|---|---|
| `client.SearchClient`, `ClientCrypto` | Encrypted query; decrypted scores feed the audit |
| `server.SearchServer` | Untrusted evaluator; extended with a `/records` endpoint and a separate malicious subclass for experiments |
| `methods.METHODS[...].extract` | Turns decrypted slots into M scores; the audit is applied after it, so it works for naive, packed and diagonal alike |
| `plaintext.normalize_embeddings` | The derivation rule for every committed dimension |
| `datasets.RetrievalDataset`, `data/embeddings/documents.npy` | Committed records (FiQA, 5,000 documents) |
| `benchmarks/common.py` | Environment capture, BLAS pinned to one thread |

## Trust model

- **Trusted offline preprocessing.** Run once by the client, or by someone the client trusts, holding the true database. It builds the manifest and Merkle tree and generates the audit challenges. Its outputs are stored client-side in `runtime/trusted/`, which Git ignores.
- **Client.** Holds the CKKS secret key, the pinned manifest digest, and the unused audit challenges. It trusts nothing that the server says.
- **Server.** Can deviate arbitrarily from the protocol for integrity purposes: it can return wrong scores, use a stale database, or serve altered records. For confidentiality the old honest-but-curious model still applies, because CKKS is not CCA-secure (see *Reaction attacks* below).
- **Not covered.** Whether the embeddings are faithful to the model, whether the documents are true, and timing or metadata leakage.

## Database commitment design (Part I)

- **Leaf record.** It binds format tag, database version, index, document id, SHA-256 of the UTF-8 text, model id, model revision, embedding dtype (`<f4`), embedding length (768), and SHA-256 of the raw little-endian float32 embedding bytes. Every field is length-prefixed (u32 big-endian length), so the encoding is injective. Leaf hash = SHA-256(0x00 ‖ record). Parent hash = SHA-256(0x01 ‖ left ‖ right).
- **Matryoshka dimensions.** Only the full 768-d embedding is committed. A dimension-d vector is *derived* by a fixed rule written in the manifest: take the first d float32 values, cast to float64, and divide by the L2 norm. One root covers all dimensions.
- **Odd numbers of leaves.** Uses the RFC 6962 (Certificate Transparency) tree shape: an unpaired node moves up unchanged, it is never duplicated. Duplicating the last node, as Bitcoin does, lets two different leaf lists share a root (CVE-2012-2459). The tree size is in the manifest, and the verifier derives the expected proof shape from (index, size), so it checks the sibling count and left/right positions rather than trusting them.
- **Manifest.** Canonical JSON with dataset, version, size, model, revision, dimensions, preprocessing rule, root, hash and tree specification. Its digest is SHA-256("ciphersearch/manifest/v1" ‖ 0x00 ‖ JSON). The client pins this digest. A root that arrives with a search response is never trusted.
- **Signatures.** Not implemented: no signature library is installed. The report explains that a signature would show *who* authorized a snapshot, not that a search was computed correctly.

## Audit protocol (Part II)

Notation: D (M × d, normalized rows), q (unit query), y = Dq.

1. **Offline.** For each challenge draw a 32-byte seed from `os.urandom`. Expand it with SHAKE-256 into r ∈ (−1, 1)^M; the r_i form a uniform grid of 2^53 points with spacing 2^−52. Store (id, seed, w = rᵀD, binding = manifest digest, d, M). One record is 32 + 8d bytes, independent of M, and holds no copy of D.
2. **Online.** Check the response structure first (ciphertext count, length, finiteness). Then, for each of k fresh records: regenerate r, compute ρ = rᵀy − w·q, and accept only if |ρ| ≤ τ for all k. Records are marked as used and never reused. Neither r, w nor ρ leaves the client.
3. **Tolerance.** τ = B · sqrt(2 ln(2/δ)), with B a bound on the honest CKKS error ‖η‖₂, taken as √M times a per-method error level calibrated on calibration queries only.
4. **Claims to prove in `report/soundness_analysis.md`.**
   - Completeness (Hoeffding): if ‖η‖₂ ≤ B and η is independent of r, then Pr[reject honest] ≤ δ.
   - Soundness: for any error e fixed independently of r, Pr[accept] ≤ τ/‖e‖∞ + 2^−53, and the per-challenge bound multiplies over k independent challenges.
   - Floating-point error is bounded with Higham's γ_n bound and shown to be far below τ.
5. **Not claimed.** Not a SNARK, not zero knowledge, not publicly verifiable, no protection against chosen ciphertexts, and B is an empirical model rather than a proven CKKS bound.

## Optional SNARK (Part IV)

gnark v0.16.5, Groth16 over BN254, using gnark's single-party development setup (insecure, educational only).

- **Circuit.** Negacyclic product c = a·b mod (X^N + 1, Q) for a small educational Q. Inputs and outputs are range-checked, and the offset Off = Q·⌈(N−1)(Q−1)²/Q⌉ keeps every coefficient sum non-negative. Quotients are bounded so that Quot·Q + c stays below the field modulus.
- **Measurements.** N = 4 to 64 or more, if time allows. (Done: N = 4 to 1024; see `experiments/polynomial_proof/README.md`.)
- **Python reference.** `experiments/polynomial_proof/reference.py`, cross-checked against the Go witness generator.

## Experiments

| RQ | Script | Measures |
|---|---|---|
| 5 | `benchmarks/merkle_benchmark.py` | Build, proof generation and verification time, proof bytes and storage for M = 100, 1,000, 5,000 and 10,000, plus real FiQA |
| 6 | `benchmarks/audit_calibration.py` | Honest CKKS outputs (naive, packed, diagonal) on separate calibration and evaluation query sets with fresh keys, giving residual distributions and false-rejection rates |
| 6 | `benchmarks/tampering_benchmark.py` | Attacks A–H; detection rate against magnitude for k = 1, 2, 4, 8; marks each attack as score-level simulation or real ciphertext-level |
| 6 | `benchmarks/audit_benchmark.py` | Offline cost, storage, online time and full recomputation for M up to 10,000, d from 128 to 768, k from 1 to 8 |
| 7 | `benchmarks/verification_overhead.py` | End-to-end time for plain, +Merkle, +audit and both, with one-time preprocessing reported separately |
| 8 | `experiments/polynomial_proof/scripts/run_snark_bench.py` (the plan named `bench.sh`; a Python runner was used instead) | Constraints, setup, proving and verification time, proof size against N |

Outputs go to `results/verification/{raw,summaries,figures}`. Original artifacts are not touched.

## Risks

- **Honest CKKS error varies with the key set.** Naive search has a slot-0 offset that changes with the rotation keys. Calibration therefore uses several key sets, and evaluation uses fresh ones.
- **Detection is limited below the noise floor.** Corruption smaller than τ (about 10^−4) cannot be told apart from CKKS error. This will be reported as a result, not hidden.
- **Full recomputation may win on speed.** A NumPy matrix-vector product at M = 10^4 takes about 0.1 ms. The audit's real advantage may be verifier *memory* (O(kd) against O(Md)), not time. Both will be measured.
- **Reaction attacks.** Any observable reaction to a rejection leaks one bit about decrypted values. The mitigation is a fresh key and session after a rejection, which is documented as only a partial fix.
- **Toolchain.** gnark must build offline from the cache. If it fails, Part IV stops and Parts I to III stand on their own.

## Acceptance criteria

- Valid records verify. All twelve tamper cases in §12 are rejected, and the tests pass.
- Honest CKKS results on held-out queries pass at the documented false-rejection rate. Corruptions of a stated magnitude are detected at measured rates that are consistent with the bound.
- Encrypted search runs end to end with both mechanisms on real FiQA, and the original modes are unchanged.
- The full test suite passes, figures are generated from saved raw data, and all documents are updated.
