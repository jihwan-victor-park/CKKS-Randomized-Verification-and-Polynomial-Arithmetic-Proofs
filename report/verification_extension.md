# CipherSearch v2: authenticated records and private probabilistic auditing

*Extension to [draft.md](draft.md). Victor Park · CPSC 4410 · December 2026 · DRAFT*

**Privacy-preserving retrieval with authenticated database membership and private probabilistic auditing of computation results.**

## Abstract

Version 1 of CipherSearch hides the query from an honest-but-curious server. Nothing checked whether the server's answer was right.

This extension adds two mechanisms, each with a narrow, stated guarantee:

- **Merkle commitment.** A commitment to the document database lets the client check that every record it fetches belongs to a pinned snapshot.
- **Randomized linear audit.** A secret audit in the style of Freivalds lets the client test the decrypted score vector y against the identity rᵀ(Dq) = (rᵀD)q, using a challenge r prepared offline and kept from the server.

Because CKKS is approximate, the audit accepts when |rᵀy − w·q| ≤ τ, with τ set from a Hoeffding bound on the honest error. We prove completeness under an error model and a soundness bound of τ/‖e‖∞ per challenge for errors chosen independently of r. We then measure both on real CKKS output for the FiQA data (5,000 documents, d = 256):

- **Honest results.** 54,000 audits of honest held-out results produced no false rejections.
- **Single altered score (simulated).** Altering one score by 10⁻³ is detected in 94% of trials with one challenge, and in 100% with four, for the diagonal method.
- **Real ciphertext tampering.** Tampering with real ciphertexts using only public keys (add_plain, swaps, replays, a wrong database) was detected in every trial at magnitudes of 10⁻³ and above.
- **Detection floor.** Changes of 10⁻⁴ are at the CKKS noise floor and are often missed.
- **Cost.** Adding both mechanisms costs about 1 ms per query, against a 72 ms diagonal search.

Three negative results matter:

- The audit is faster than recomputing Dq only in some regimes. Its clearer benefit is that the client does not need to store D.
- A server that learns the challenge, or receives accept/reject feedback on a reused challenge, defeats the audit. We demonstrate both.
- One calibration key set violated the error model, though no false rejection followed.

An optional experiment proves a single negacyclic polynomial multiplication with Groth16 and shows why proving the full CKKS computation this way is far out of reach.

## 1. What changed and why

v1's threat model had the server follow the protocol. The new research questions ask what a client can check when the server may not:

- **RQ5.** Can the client authenticate that retrieved records belong to a pinned database snapshot, and what does that cost?
- **RQ6.** Can a lightweight secret randomized audit detect incorrect encrypted search results, given that CKKS is approximate?
- **RQ7.** What are the latency, storage and privacy costs of adding both, compared with v1?
- **RQ8 (optional).** What does it take to prove one negacyclic polynomial multiplication, the core of a CKKS ciphertext–plaintext product, in a SNARK?

None of the constructions are new:

- Merkle trees are due to Merkle [1], and the tree shape follows RFC 6962 [2].
- Randomized checking of a linear map is Freivalds' idea [3], here applied to an approximate result.
- Negacyclic multiplication is the ring operation of RLWE schemes.

The contribution is the integration with an encrypted-search pipeline, an analysis of what the approximate setting does to the soundness argument, and measurements on real CKKS outputs.

## 2. Trust model

| Party | Holds | Trusted for |
|---|---|---|
| **Trusted preprocessor** (the client, or someone it trusts, run once offline) | The true database | Building the manifest and Merkle tree; generating audit challenges (r, w = rᵀD) |
| **Client** | CKKS secret key, pinned manifest digest, unused challenges | Everything it checks itself |
| **Server** | Public keys, the database, the Merkle tree | Nothing (integrity); honest-but-curious (confidentiality, see §5.4) |

Two facts follow and are easy to overlook:

- **Neither mechanism works without the trusted preprocessing.** A Merkle root sent by the server during a search proves nothing: the server can build a tree over any database it likes. The client therefore pins the SHA-256 digest of the manifest, obtained out of band, and refuses a server whose manifest has a different digest. The audit vector w = rᵀD must be computed by someone who knows the real D and r. A client with neither D nor a trusted w cannot run the audit.
- **The challenges must stay secret.** The server never sees r, w, the residual ρ, or, as far as the protocol allows, whether the client accepted (§5.3).

No signatures were implemented. The Python `cryptography` package is not installed and no other dependency was added. A signature on the manifest would show *who* authorized a snapshot. It would not show that any search was computed correctly.

## 3. Authenticated database (RQ5)

**Records.** Each document becomes a canonical record (`commitments/serialization.py`). The fields are format tag, database version, index, document id, SHA-256 of the UTF-8 text, model id and revision, dtype `<f4`, length 768, and SHA-256 of the raw little-endian float32 embedding. Each field is prefixed with its length as a 4-byte big-endian integer. This makes the encoding injective: no two different records serialize to the same bytes, unlike plain concatenation, where ("ab", "c") and ("a", "bc") would collide.

Only the full 768-dimensional embedding is committed. A d-dimensional search vector is *derived* by a rule fixed in the manifest: first d values, cast to float64, divided by the L2 norm. One root therefore covers every Matryoshka dimension.

**Tree.** The tree follows RFC 6962:

- Leaf = SHA-256(0x00 ‖ record) and node = SHA-256(0x01 ‖ left ‖ right). The prefixes separate the leaf and node domains, so an internal node cannot be passed off as a leaf.
- An unpaired node is promoted unchanged. Duplicating it instead, as Bitcoin does, lets two different leaf lists share a root (CVE-2012-2459).
- The verifier derives the expected number of siblings and their left/right positions from (index, tree size), with the size taken from the pinned manifest. It never trusts a shape the server supplies.

**Manifest.** The manifest is canonical JSON: dataset, version, size, model, revision, dimensions, derivation rule, root, and hash and tree specification. Its digest is SHA-256("ciphersearch/manifest/v1" ‖ 0x00 ‖ JSON).

**What a membership proof shows, and what it does not.** A valid proof shows that *this record is at index i of the committed snapshot*. It does not show:

- that the search scores were correct;
- that the top-k is the true top-k;
- that no better document was left out;
- that the text is true;
- that the embedding faithfully represents the text.

A Merkle proof is also not a zero-knowledge proof: it reveals the record and the sibling hashes.

**Privacy cost.** Fetching record i from the server tells the server i. v1 kept public texts locally for exactly this reason (SECURITY.md, item 3). In v2, record fetching is opt-in (`--verify`), and the server logs the indices so the leak is visible. Hiding them would need private information retrieval.

**Measurements** (`results/verification/raw/merkle.csv`, Figure B):

| Documents | Proof siblings (max) | Commit (build) | Verify one proof |
|--:|--:|--:|--:|
| 1,000 | 10 (320 B) | 4.5 ms | 3.0 µs |
| 10,000 | 14 (448 B) | 47 ms | 5.0 µs |
| FiQA, 5,000 | 13 (416 B) | 24 ms | 4.0 µs |

- On FiQA, verifying a record against its text (hashing about 844 bytes of text, then the path) takes 8.4 µs.
- Storing the whole tree takes 320 KB.
- The root was identical across rebuilds.

Tests reject all of the following: altered text, a different embedding, index, version, model, revision or dtype, a wrong sibling, a flipped direction, an extra or missing sibling, a proof for another index, and a record from another snapshot (`tests/test_merkle.py`, `tests/test_manifest.py`).

## 4. Randomized audit (RQ6)

### 4.1 The check

Let D be the M × d matrix of normalized document vectors, q the unit query, and y the decrypted score vector the client obtains. Honestly, y = Dq + η, where η is small CKKS error.

- **Offline.** The trusted preprocessor draws a 32-byte seed from `os.urandom` and expands it with SHAKE-256 into r ∈ (−1, 1)^M, a uniform grid of 2^53 values. It stores the seed and w = rᵀD.
- **Online.** The client regenerates r and computes ρ = rᵀy − w·q. It accepts only if |ρ| ≤ τ for each of k challenges, and marks every challenge as used.

In exact arithmetic, rᵀ(Dq) = (rᵀD)q, so ρ = rᵀη + (floating-point error).

The stored record is 32 + 8d bytes (2,080 bytes at d = 256), independent of M. This is the property that matters: the client does not need D.

### 4.2 Why it works, and how far

The full proofs are in [soundness_analysis.md](soundness_analysis.md).

- **Completeness.** Suppose ‖η‖₂ ≤ B and η does not depend on r. Hoeffding's inequality then gives Pr[|rᵀη| > B·√(2 ln(2/δ))] ≤ δ. We set δ = 2⁻³⁰ and B = √M · σ̂. Here σ̂ is twice the largest per-score RMS error seen on *calibration* queries under three key sets, measured separately for each method. Evaluation used separate queries and fresh keys. Floating-point error is bounded separately with Higham's γ_n. It is 2.5·10⁻¹⁰ to 2.3·10⁻⁸, at least 2,500 times smaller than τ.
- **Soundness, one challenge.** Let y = Dq + e for an error e chosen without knowledge of r. Let j be an index where |e_j| = ‖e‖∞. Conditioned on every other r_i, ρ is r_j e_j plus a constant, and r_j is (nearly) uniform on (−1, 1). So Pr[accept] ≤ τ/‖e‖∞ + 2⁻⁵³.
- **k challenges.** For independent challenges this becomes (τ/‖e‖∞ + 2⁻⁵³)^k.

**What this is not.** It is not Freivalds' algorithm itself, which works over a finite field and has error at most 1/|S|. Here the bound depends on τ/‖e‖∞ and is meaningless for errors below τ. It is also not a SNARK, not zero-knowledge, and not publicly verifiable: only the holder of r can check. The error model B is empirical, not a proven bound on CKKS noise. The bound holds only for errors chosen independently of r, which is why r must stay secret (§5.3).

### 4.3 Honest results pass

These are real CKKS searches on FiQA with held-out queries and fresh keys (`honest_audit.csv`):

| Method, d, M | τ | Checks | False rejections | Largest |ρ|/τ |
|---|--:|--:|--:|--:|
| diagonal, 256, 5,000 | 5.9·10⁻⁵ | 24,000 | 0 | 0.16 |
| packed, 256, 5,000 | 3.1·10⁻⁴ | 12,000 | 0 | 0.61 |
| naive, 256, 1,000 | 9.9·10⁻⁴ | 6,000 | 0 | 0.07 |
| diagonal, 768, 5,000 | 5.9·10⁻⁵ | 12,000 | 0 | 0.19 |

The normalized residual ρ/‖η‖₂ has standard deviation 0.572–0.580. The theory for r uniform on (−1, 1) predicts 1/√3 = 0.577. This supports modelling ρ as a sum of independent terms.

**Honest caveat.** For packed search, one evaluation key set produced a per-score RMS error of 1.24·10⁻⁶. That is 3.7 times the calibration maximum and above the model's σ̂ = 6.6·10⁻⁷, so the error model was violated for 20 of 60 evaluation queries. The audit still accepted every check, with a largest |ρ|/τ of 0.61, because Hoeffding's bound has room to spare. But the completeness guarantee did not formally hold for those queries. The cause is not known. The error is not a constant offset (de-meaned RMS 1.20·10⁻⁶). A deployment would calibrate over more key sets or widen the safety factor; this one does not hide the observation.

### 4.4 Detection

**Score-level simulation (labelled as such).** Corruptions are added to *real decrypted honest outputs* of held-out queries. Each test uses 400 trials and fresh challenges (`tampering_score_level.csv`, Figure D). These experiments show what the audit detects when given a corrupted vector. They are not attacks on ciphertexts.

Attack A, one score changed by a, detection rate with k = 1 / k = 4:

| a | diagonal | packed |
|--:|--:|--:|
| 10⁻¹ | 1.00 / 1.00 | 1.00 / 1.00 |
| 10⁻² | 1.00 / 1.00 | 0.98 / 1.00 |
| 10⁻³ | 0.94 / 1.00 | 0.68 / 0.99 |
| 10⁻⁴ | 0.39 / 0.89 | 0 / 0 |
| 10⁻⁵ | 0 / 0 | 0 / 0 |

With k = 1, detection matches the theory. Since r_j is uniform, Pr[detect] ≈ 1 − τ/a:

| Configuration | a | Measured | Predicted |
|---|--:|--:|--:|
| diagonal | 10⁻³ | 0.9415 | 0.9409 |
| packed | 10⁻³ | 0.693 | 0.692 |
| naive | 10⁻² | 0.905 | 0.901 |

These use 24,000 trials each (`tolerance_policies.csv`).

The other attacks (results at k = 4):

- **Promotion.** Moving a document from ranks 11–100 to first changes its score by a median of 0.11 and is detected in ≥ 99.7% of trials even at k = 1. The *smallest* change that lifts a document into the top 10 (median 1.4–1.8·10⁻³) is detected in 97.3% of trials (diagonal) and 77% (packed). That is the case that matters for search, and it lies close to the noise floor.
- **Permutations.** Swapping ranks 1 and 2, swapping first with a random document, or a random permutation: detected in ≥ 99% of trials.
- **Replays.** Returning the honest answer to another query: detected in 100% of trials.
- **Wrong database.** Replacing one document: detected in 100% of trials. Perturbing all vectors by relative size 10⁻⁴ (score changes of about 2·10⁻⁵): detected in 100% of trials (diagonal) but only 63% (packed). Many small coordinated errors add up in rᵀe even when each is below τ.

**Ciphertext-level tampering (real CKKS).** The server alters ciphertexts using only public operations, with no secret key. The client decrypts, checks structure, and runs four challenges (`tampering_ciphertext_level.csv`; 20 queries for diagonal, 5 for packed). Results by attack, diagonal / packed:

| Attack | Diagonal | Packed | Caught by |
|---|---|---|---|
| Honest results | 0/20 rejected | 0/5 rejected | — |
| add_plain +0.1, +0.01, +0.001 to one document | 20/20 each | 5/5 each | audit |
| add_plain +10⁻⁴ | 17/20 | 0/5 | audit |
| Dropped ciphertext | all | all | structure check |
| Ciphertexts decrypted under another session's key | all | all | sanity check: the scores fall far outside [−1, 1] |
| Swapped ciphertexts | all | all | audit |
| Replay of the previous answer | 19/19 | 4/4 | audit |
| Replace-one database | all | all | audit |
| Perturb-all database | all | all | audit |
| Shifted database | all | all | audit |

The first version of the replay experiment accepted one of 19 replays. The same query had been drawn twice in a row, so the "replay" was the correct answer. That run is kept in `raw/other_runs/` with a note, and queries are now drawn without replacement.

**Tolerance policies** (Figure E, packed, k = 1, all with 0 false rejections):

| Policy | τ | Detects a = 10⁻³ | Detects a = 10⁻² |
|---|--:|--:|--:|
| Hoeffding (ours) | 3.1·10⁻⁴ | 0.69 | 0.97 |
| Cauchy–Schwarz (‖r‖₂‖η‖₂, deterministic) | 1.9·10⁻³ | 0 | 0.81 |
| ℓ1 worst case | 7.8·10⁻³ | 0 | 0.21 |

The probabilistic tolerance is what makes 10⁻³ corruptions detectable at all.

### 4.5 Challenge management

Each challenge is single-use:

- A ledger, fsynced before the challenge is used, records consumed ids.
- When the pool is exhausted, the client stops auditing rather than reusing a challenge. The benchmark hit this case once and it behaved as designed.
- Pool files are written with permissions 0600.
- The repr of a challenge record hides the seed and w, and audit results keep residuals out of their repr. Benchmark CSVs contain rates and τ, never seeds, r, w or ρ.

## 5. Security analysis

### 5.1 Property matrix

| Property | CKKS (v1) | Merkle + pinned manifest | Randomized audit | SNARK experiment |
|---|---|---|---|---|
| Query and scores hidden from the server | Yes (RLWE, honest-but-curious) | No effect | No effect while challenges stay secret | n/a |
| Fetched record belongs to the pinned snapshot | No | **Yes** (SHA-256 collision resistance) | No | No |
| Record text unaltered | No | **Yes** | No | No |
| Scores computed from the committed D and this query | No | No | **Probabilistically**, for errors above about τ, chosen independently of r | One toy ring product only |
| Top-k is the true top-k | No | No | Only as far as the score check reaches; changes below τ can reorder near-ties | No |
| Replayed or stale answer | No | Stale records: yes | **Yes** (scores fail for the new q) | No |
| Errors below the CKKS noise floor (about 10⁻⁴) | No | No | **No** | n/a |
| Public verifiability, or verification without trusted preprocessing | No | No (needs a pinned digest) | No (needs secret r and w) | Verifier needs only the vk, but the dev setup is not trustworthy |
| Zero knowledge | n/a | No (a proof reveals the record) | No (nothing to hide from the client) | Yes for the private p in CtPtMul |
| Confidentiality against an actively malicious server | No (CKKS is not CCA-secure) | No | No; the audit adds a feedback channel (§5.4) | No |
| Metadata (timing, sizes, fetched indices) | No | **Worse**: the fetched indices leak | Accept/reject may leak through behaviour | n/a |

Each row is the guarantee of one mechanism under its own assumptions. They do not combine into "verifiable private search".

### 5.2 Assumptions, collected

- SHA-256 is collision-resistant, and SHAKE-256 behaves as a random function for expanding seeds.
- `os.urandom` is a good randomness source.
- The manifest digest is pinned through a trusted channel.
- w = rᵀD was computed by a trusted party over the true D.
- Challenges are fresh and secret.
- Honest CKKS error satisfies ‖η‖₂ ≤ √M·σ̂ (empirical, §4.3).
- The corruption is chosen independently of r.

### 5.3 Known and reused challenges (demonstrated)

`tampering_benchmark.py` runs two attacks as score-level simulations:

- **Known challenge.** A server that knows r adds an error e with rᵀe = 0. For every leaked challenge, 200 of 200 corrupted answers were accepted by that challenge. Fresh challenges rejected 200/200 (diagonal) and 199/200 (packed).
- **Reused challenge with feedback.** The client reuses one r and reveals accept/reject. An adaptive server finds an accepted corruption of size about 10⁻² in 29 of 30 runs per configuration. It needed a median of 3,608 queries (diagonal) or 719 (packed). The corruption it found was then accepted 97–98% of the time by the reused challenge and rejected 100% of the time by fresh ones.

This is why challenges are single-use and secret, and why the soundness claim is limited to non-adaptive errors.

### 5.4 Reaction attacks

When the audit rejects, the client may behave differently: no ranking, no record fetch, a new session. A malicious server can watch for this. Each query then leaks about one bit: whether the decrypted vector passed a test involving the secret r. More importantly, it is a decryption-dependent signal on a ciphertext the server chose.

CKKS is not secure against chosen ciphertexts. Li and Micciancio [8] show that even passive knowledge of decryptions can reveal the key. v2 does **not** fix this. It reduces the damage: after any rejection the client discards its CKKS keys and starts a new session (`AuthenticatedSearchClient._reject`). Feedback is then tied to keys that are never used again. That limits key-recovery attacks that need many queries under one key. It does not hide the rejection itself.

### 5.5 Other limits

- The audit does not detect corruption below about τ: 6·10⁻⁵ for the diagonal method and 3·10⁻⁴ for packed, at M = 5,000.
- Neither mechanism says anything about the embedding model, or whether documents are true or relevant.
- The fetched-record leak (§3) remains.
- The local prototype has no TLS or authentication (SECURITY.md).

## 6. Cost (RQ7)

**Online audit compared with recomputation** (`audit_cost.csv`, Figure C, median µs, d = 256, k = 4):

| M | Recompute Dq (client holds D) | Audit, regenerating r from the seed | Audit, stored r |
|--:|--:|--:|--:|
| 1,000 | 4.4 | 45.5 | 4.3 |
| 5,000 | 16.9 | 171.6 | 5.3 |
| 10,000 | 115.7 | 329.5 | 5.6 |

The audit is **not** faster everywhere:

- Regenerating r with SHAKE-256 costs O(kM) and dominates the seeded audit. With k = 4, the seeded audit beats a NumPy recomputation only at M = 10,000, d = 768 (332 µs vs 468 µs), and ties at M = 5,000, d = 768.
- With k = 1, the seeded audit wins for M = 5,000 at d ≥ 512 and for M = 10,000 at d ≥ 256.
- Storing r as well (8M more bytes per challenge) makes the audit 2–82 times faster than recomputation for M ≥ 5,000.

Recomputation requires the client to hold D: 5.1 MB of float32 at M = 5,000, d = 256. If it does, and D is the committed one, plain recomputation is the simpler check. The audit's real advantages are that the verifier stores only 2 KB per challenge, and that the O(Md) work moves offline. Theoretical operation counts in Figure C are labelled as such and are not latency claims.

**End to end** (`verification_overhead.csv`, Figure F; FiQA, d = 256, 16 queries per variant, real server process, median):

| Method | Original | + Merkle (fetch and verify 10 records) | + audit (k = 4) | + both |
|---|--:|--:|--:|--:|
| diagonal | 72.0 ms | 72.8 ms | 72.8 ms | 73.1 ms |
| packed | 1,616 ms | 1,578 ms | 1,577 ms | 1,576 ms |

The packed differences are noise: the variants are faster than the original, which they cannot really be. The components are:

- audit: 0.33–0.35 ms;
- fetching 10 records: 0.51–0.71 ms (about 24 KB);
- verifying them: 0.11–0.12 ms.

All 128 searches were accepted and all fetched records verified. These runs were on battery power with a load average of about 4 (`verification_one_time.json`), so treat differences below a few percent as noise.

**One-time costs.**

| Item | Cost |
|---|---|
| Commitment | 29 ms |
| Audit challenges | 0.09 ms each to generate, 2,080 B each to store |
| Merkle tree | 320 KB on the server |
| Pinned manifest | 727 B |

## 7. Optional: proving one ring multiplication (RQ8)

Details: [experiments/polynomial_proof/README.md](../experiments/polynomial_proof/README.md). The experiment uses gnark v0.16.5 [9] and Groth16 [10] on BN254, with a single-party development setup. That setup is insecure and educational only.

**Statement.** c = a · b in Z_Q[X]/(X^N + 1), for a toy single prime Q (17 or 32 bits).

**The point to get right.** The SNARK's native field F_r (r ≈ 2^254) is not Z_Q. The circuit:

- range-checks every coefficient from both sides (x and Q − 1 − x), so that 0 ≤ x < Q;
- adds an offset Off ≡ 0 (mod Q) so that the signed negacyclic sums are non-negative;
- asserts T_k = quot_k·Q + c_k with range-checked quotients;
- refuses parameters where either side could reach r.

Equality in F_r is then equality over the integers.

The tests include two witnesses that satisfy the equation in F_r but are wrong mod Q: an unreduced output c + Q, and a "negative" field element S_k mod r. Both are rejected by the range checks. Go and Python agree on 25 cross-check vectors.

A second circuit proves (c0·p, c1·p) with the plaintext polynomial p private, bound to a public MiMC commitment. This is one RNS limb of the operation the server performs per database block. Here the zero-knowledge property of Groth16 is used for something.

**Measured** (Figure G, 5 proofs per point, all verified, 32-bit Q):

| N | Constraints | Prove | Verify | Setup | Proving key |
|--:|--:|--:|--:|--:|--:|
| 64 | 19,392 | 25 ms | 0.61 ms | 0.57 s | 3.7 MB |
| 256 | 127,232 | 95 ms | 0.68 ms | 2.6 s | 18 MB |
| 1024 | 1,300,480 | 1.35 s | 1.05 ms | 23.5 s | 176 MB |

The proof is 164 bytes. Constraints grow as N² (81% of them at N = 1024 are the a_i·b_j products).

Scaling the N = 1024 run by the N² term gives an estimate for N = 8192: about 83 million constraints and an 11 GB proving key for **one** product modulo **one** prime. This is an estimate, not a measurement. A diagonal query performs 512 ciphertext–plaintext products and 45 key switches over three RNS limbs. So this approach, without NTT circuits and CKKS-specific proof systems, is far from proving CipherSearch. It proves one ring multiplication and nothing about any ciphertext the real server produced.

## 8. Discussion

**What each mechanism buys.**

- The Merkle commitment is cheap: microseconds to verify, with a 29 ms commitment. Its guarantee is crisp, but it covers only the records the client chooses to fetch, and fetching them leaks which ones.
- The audit is cheap online: under 0.4 ms. It catches every gross manipulation tried, including all ciphertext-level attacks of size 10⁻³ and above. But its guarantee is conditional on an error model, on secrecy, and on errors exceeding the noise floor.
- The minimal top-10 promotion sits at 1.4–1.8·10⁻³, only 4.5–30 times above τ. That margin is why packed search, whose τ is five times larger, detects it less reliably than diagonal search (77% against 97% at k = 4).

**Lower CKKS noise means a stronger audit.** τ scales with the honest error, so the method with the least error (diagonal) gets the strongest audit. The noise floor also limits what *any* tolerance-based check can do. A verifier cannot tell a 10⁻⁵ manipulation from CKKS rounding.

**Negative findings, stated plainly.**

- The seeded audit is slower than recomputation in most measured configurations.
- One key set broke the calibrated error model.
- A known or reused challenge makes the audit useless, and we demonstrated an attack.
- The fetched-record leak makes v2's privacy strictly weaker than v1's when `--verify` is on.
- One unit test for the perturbed database was found to fail about 17% of the time, because its corruption sat near τ. It was rewritten to assert only a regime with 0 failures in 3,000 trials. The small-corruption rate is reported here as a measurement.

## 9. Related work

- **Verifiable computation, general.** Gennaro, Gentry and Parno [4] outsource computation using FHE and garbled circuits, with a one-time expensive preprocessing step and a secret verification key. This is the same trust shape as our preprocessed challenges.
- **Verifiable computation on encrypted data.** Fiore, Gennaro and Pastro [5] give verifiable computation over encrypted data with homomorphic MACs. Rinocchio [6] builds SNARKs over rings such as Z_Q, avoiding the field-mismatch problem that our circuit handles with range checks.
- **Verifiable FHE.** Viand, Knabenhans and Hithnawi [7] survey verifiable FHE and argue that integrity attacks matter even when confidentiality is the goal. Cascudo et al. (CRYPTO 2025) address verifiable computation specifically for *approximate* schemes such as CKKS. That is the setting where our tolerance-based audit gives only a statistical guarantee.
- **Freivalds.** The randomized check of a matrix product is due to Freivalds [3]; Thaler [11, ch. 2] presents it as the starting point for interactive proofs.
- **Merkle commitments.** Merkle [1]; Certificate Transparency's tree format [2].
- **Private search.** Tiptoe (draft.md, ref. 4) for private search at scale.

## 10. References

1. R. C. Merkle. A Digital Signature Based on a Conventional Encryption Function. CRYPTO '87, LNCS 293, pp. 369–378. [doi:10.1007/3-540-48184-2_32](https://doi.org/10.1007/3-540-48184-2_32)
2. B. Laurie, A. Langley, E. Kasper. Certificate Transparency. RFC 6962, 2013. [rfc-editor.org/rfc/rfc6962](https://www.rfc-editor.org/rfc/rfc6962)
3. R. Freivalds. Probabilistic Machines Can Use Less Running Time. IFIP Congress 1977, pp. 839–842.
4. R. Gennaro, C. Gentry, B. Parno. Non-Interactive Verifiable Computing: Outsourcing Computation to Untrusted Workers. CRYPTO 2010, LNCS 6223, pp. 465–482. [ePrint 2009/547](https://eprint.iacr.org/2009/547)
5. D. Fiore, R. Gennaro, V. Pastro. Efficiently Verifiable Computation on Encrypted Data. CCS 2014, pp. 844–855. [ePrint 2014/202](https://eprint.iacr.org/2014/202)
6. C. Ganesh, A. Nitulescu, E. Soria-Vazquez. Rinocchio: SNARKs for Ring Arithmetic. Journal of Cryptology 36(4), 2023. [ePrint 2021/322](https://eprint.iacr.org/2021/322)
7. A. Viand, C. Knabenhans, A. Hithnawi. Verifiable Fully Homomorphic Encryption. [arXiv:2301.07041](https://arxiv.org/abs/2301.07041)
8. B. Li, D. Micciancio. On the Security of Homomorphic Encryption on Approximate Numbers. EUROCRYPT 2021. [ePrint 2020/1533](https://eprint.iacr.org/2020/1533)
9. gnark v0.16.5, ConsenSys. [github.com/Consensys/gnark](https://github.com/Consensys/gnark)
10. J. Groth. On the Size of Pairing-Based Non-interactive Arguments. EUROCRYPT 2016, pp. 305–326. [ePrint 2016/260](https://eprint.iacr.org/2016/260)
11. J. Thaler. Proofs, Arguments, and Zero-Knowledge. Foundations and Trends in Privacy and Security 4(2–4), 2022.
12. W. Hoeffding. Probability Inequalities for Sums of Bounded Random Variables. JASA 58(301):13–30, 1963.
13. N. J. Higham. Accuracy and Stability of Numerical Algorithms, 2nd ed. SIAM, 2002.
14. I. Cascudo, A. Costache, D. Cozzo, D. Fiore, A. Guimarães, E. Soria-Vazquez. Verifiable Computation for Approximate Homomorphic Encryption Schemes. CRYPTO 2025 (LNCS 16006).

Reference 14 is cited by venue; its ePrint number was not confirmed. Reference 3 is cited from secondary sources (Thaler [11]); the original proceedings were not consulted.
