# Learning guide

Read this to be able to explain CipherSearch without notes. Each section covers one idea: what problem it solves, how the math works, where the code is, and what can go wrong. Section 14 is a mock oral defense. Part II (sections 15 to 17) covers version 2, the integrity extension, with its own oral-defense questions.

Suggested route: sections 1 to 6 in one sitting, then run `python scripts/smoke_test.py` and match each printed line to a section. Do 7 to 9 the next day. Finish with section 14, answering aloud before reading the answers.

## The project in four sentences

A client wants to search a server's public documents without revealing the query. It turns the query into a vector, encrypts the vector with CKKS, and sends only the ciphertext. The server multiplies the *encrypted* query by its *plaintext* document vectors and returns encrypted similarity scores, which only the client can decrypt. The research part is making this fast: packing many documents into one ciphertext, shortening the vectors, and rearranging the computation so that the expensive operation is done rarely.

## Symbols

| Symbol | Meaning | Value here |
|---|---|---|
| N | ring dimension | 8192 |
| S | slots per ciphertext, N/2 | 4096 |
| d, p | embedding dimension; d rounded up to a power of two | 256, 256 |
| M | number of documents | 5000 |
| B | documents per packed batch, S/p | 16 |
| T | number of batches, M/B rounded up | 313 |
| Δ | scaling factor | 2^40 |
| Q | ciphertext modulus | product of primes |

---

## 1. Computing on data you cannot read

**Problem.** HTTPS protects a query in transit, but the server decrypts it in order to search. An investment bank searching "acquisition targets in semiconductors" has just told the server its strategy.

**Idea.** Find an encryption scheme where operations on ciphertexts act on the hidden messages. Here is a toy. To hide a number m, pick a secret random s and publish c = m + s. Someone holding c₁ = m₁ + s₁ and c₂ = m₂ + s₂ can add them without knowing anything:

c₁ + c₂ = (m₁ + m₂) + (s₁ + s₂)

The owner subtracts s₁ + s₂ and gets m₁ + m₂. The worker computed a sum it never saw. The worker can also multiply by a *public* number: 5c = 5m + 5s.

That is nearly all CipherSearch needs. A similarity score is a sum of (secret query number) × (public document number). Real schemes add two things the toy lacks: one short key that protects many messages, and efficient handling of thousands of numbers at once.

**Kinds of homomorphic encryption.**

| Kind | Can compute |
|---|---|
| Linear | Additions, and multiplication by public numbers |
| Leveled | Also secret × secret, up to a depth fixed in advance. **This is how CKKS is used here.** |
| Fully homomorphic | Any depth, using *bootstrapping* to refresh ciphertexts |

Bootstrapping is slow, and we never need it: our computation is one multiplication deep.

---

## 2. What a CKKS ciphertext is

**Ring-LWE in plain words.** Take a secret s. Hand out pairs (a, b) where a is random and b = a·s + e for a small random error e. Without e, anyone could solve for s. With e, the pairs are believed to look completely random. That belief is the Ring-LWE assumption, and it is thought to hold even against quantum computers.

Here a, s and e are not numbers but polynomials with N = 8192 coefficients, in the ring

R_Q = Z_Q[X] / (X^N + 1)

"mod X^N + 1" means X^N = −1, so degrees never exceed N − 1. "mod Q" means coefficients wrap around at Q. Polynomials are used because one ring element carries thousands of numbers and multiplies quickly.

**Encryption.** A ciphertext is a pair c = (c₀, c₁) with

c₀ + c₁·s = m + e (mod Q)

To anyone without s, the pair looks random. With s, compute c₀ + c₁·s and read m, slightly blurred by e.

This is a simplified model. It leaves out the RNS representation (section 5) and the key-generation details.

**Why approximate?** In CKKS the error e is never removed. It is treated like rounding error, as in floating point. That is fine here: whether a score is 0.8124 or 0.8124003 does not matter.

**In the code:** `ClientCrypto` in [client.py](src/ciphersearch/client.py). `test_wrong_key_decrypts_to_noise` in [test_ckks.py](tests/test_ckks.py) shows what another key sees.

---

## 3. From a list of numbers to a polynomial

**Problem.** Our data is a list of real numbers. The ring wants a polynomial with integer coefficients.

**Idea.** A polynomial is determined by its values at enough points. So choose the polynomial whose *values* at certain points are our numbers. Those values are the **slots**. The points are complex roots of X^N + 1, and they come in conjugate pairs, so N coefficients give only N/2 free slots.

**Worked example (N = 4, two slots).** Encode the vector (3, −1). The evaluation points are ζ = e^{iπ/4} and ζ³. The polynomial

m(X) = 1 + √2·X − √2·X³

works, because ζ − ζ³ = √2 and so:

- m(ζ) = 1 + √2·√2 = **3**
- m(ζ³) = 1 − √2·√2 = **−1**

The coefficients (1, 1.414, 0, −1.414) look nothing like the slots (3, −1). **Slots are values; coefficients are what is stored.** This is the most common confusion about CKKS.

**Now the integers.** Coefficients must be integers, so multiply by Δ and round. With Δ = 64: (64, 91, 0, −91), since 64√2 = 90.51. Decode by evaluating and dividing by 64: the slots come back as **3.011** and **−1.011**. We asked for 3 and −1. That gap is encoding error, and it shrinks as Δ grows. We use Δ = 2^40, about a trillion.

**Why slots are worth the trouble.** Evaluating at a point respects multiplication: (m·p)(ζ) = m(ζ)·p(ζ). So **multiplying two polynomials multiplies all the slots pairwise**: 4096 multiplications for the price of one. That is the "SIMD" in the title.

**In the code:** `Evaluation.encode` in [ckks_backend.py](src/ciphersearch/ckks_backend.py).

---

## 4. Multiplying an encrypted vector by a public one

The server holds (c₀, c₁) and a public polynomial p. It computes (c₀·p, c₁·p). To decrypt:

c₀·p + c₁·p·s = p·(c₀ + c₁·s) = p·m + p·e

The message became p·m, and the ciphertext still has **two** parts.

**Compare ciphertext × ciphertext.** Multiplying (c₀ + c₁s)(c₀′ + c₁′s) produces an s² term, so there are three parts, and an extra step called *relinearization* is needed to get back to two. Our documents are public, so we never face this. `test_plaintext_multiplication_keeps_two_components` checks it.

**Scale.** The query carries a factor Δ and so does the document, so the product carries Δ² = 2^80. Left alone, scales would soon exceed Q. Section 5 fixes that.

---

## 5. Rescaling, the modulus chain, and depth

Q is a product of primes, and a ciphertext is stored as one copy per prime (the *RNS* representation). Our configuration `[60, 40, 40, 60]` lists prime sizes in bits:

| Prime | Job |
|---|---|
| 60 | The last one standing; leaves room for the final answer |
| 40 | Spent by a rescale |
| 40 | Spent by a second rescale (spare) |
| 60 | "Special" prime, used only inside rotations |

**Rescaling** divides the ciphertext by one 40-bit prime. The scale drops from 2^80 back to about 2^40, and the ciphertext becomes smaller and faster. The price is that the prime is gone. The number of multiplications you can chain is the **multiplicative depth**.

**Our depth is one.** Every product is computed in parallel from the fresh query, and then everything is added. Nothing is multiplied twice. So one rescale is enough and bootstrapping is pointless.

That also means the second 40-bit prime is wasted. The parameter experiment tests `[60, 40, 60]`, which drops it and runs almost twice as fast. So our default is not the best choice, and you should say so if asked.

**Why not a huge Q for more precision?** Security. For a fixed N, a larger Q makes Ring-LWE *easier* to break. At N = 8192 and 128-bit security the limit is 218 bits; we use 200.

**In the code:** `Evaluation.rescale`; `CkksParams` in [config.py](src/ciphersearch/config.py). `test_insecure_parameters_are_rejected` shows SEAL refusing a bad choice.

---

## 6. Rotation, and adding up the slots

**Problem.** After multiplying, one ciphertext holds all the products in separate slots: (q₁d₁, q₂d₂, …). A dot product needs their *sum*, but ciphertext addition only combines slot j with slot j. Nothing so far lets slots talk to each other.

**Rotation** shifts every slot: (a, b, c, d) → (b, c, d, a).

**How it works.** Replace X by X³ in the polynomial. From section 3, m(X) = 1 + √2X − √2X³ has slots (3, −1). Substituting X³ for X and using X⁴ = −1 gives 1 − √2X + √2X³, whose slots are (**−1, 3**). The slots moved. In general, rotating by k slots is the substitution X → X^(3^k). This is called an *automorphism*.

**Why it is expensive.** The substitution hits the secret key too: the result decrypts under s(X³), not s(X). To get back, the server uses a **rotation key** (also called a Galois key), which is essentially s(X³) encrypted under s(X). Applying it is called *key switching*, and it costs about ten times as much as a plaintext multiplication. **This one fact drives the whole project.**

**Rotate-and-add.** To sum p slots, double up:

| Step | Slots |
|---|---|
| Start | 5, 12, 21, 32 |
| Rotate by 1 and add | **17**, 33, **53**, 37 |
| Rotate by 2 and add | **70**, 70, 70, 70 |

Each round doubles how many original values a slot contains, so p values need log₂ p rounds: 8 rotations for 256 dimensions rather than 255.

That table assumes exactly four slots. With 4096 slots and zeros elsewhere, the smoke test prints `[70, 65, 53, 32]`: only slot 0 is right, because the others run off into the zeros.

**In the code:** `encrypted_batch_dot_product` in [packed_search.py](src/ciphersearch/packed_search.py); `galois_element` in [ckks_backend.py](src/ciphersearch/ckks_backend.py).

**A trap we hit.** The Python binding takes the *exponent* 3^k when generating keys, not the step k. Passing steps either fails or makes the wrong keys.

---

## 7. Normalization

Cosine similarity is (q·d) / (‖q‖‖d‖). Division and square roots are painful under encryption. But if both vectors are scaled to length 1 *beforehand*, the denominator is 1 and only the dot product is left. The client normalizes before encrypting and the server normalizes its public documents, so the encrypted work shrinks to one multiplication and a sum.

**In the code:** `normalize_embeddings` in [plaintext.py](src/ciphersearch/plaintext.py).

---

## 8. SIMD packing: the core optimization

**Problem.** One document uses 256 of 4096 slots. The naive method wastes 94% of every ciphertext.

**Idea.** Put 16 documents side by side and repeat the query 16 times. With 4 dimensions and 16 slots:

```
query     1 2 3 4 | 1 2 3 4 | 1 2 3 4 | 1 2 3 4     (encrypted once)
documents 5 6 7 8 | 1 1 1 1 | 2 2 2 2 | 3 3 3 3     (public)
product   5 12 21 32 | 1 2 3 4 | 2 4 6 8 | 3 6 9 12
```

Rotate-and-add by 1 and 2, and the **first slot of each block** holds that document's score: 70, 10, 20, 30.

**The garbage slots.** Slot 1 ends up with 12 + 21 + 32 + 1 = 66: three products from document 1 and one from document 2. It is not any document's score. Only slots 0, p, 2p, … are valid. Reading the wrong slot gives plausible but wrong numbers, so `extract_block_scores` is tested hard.

**Why it is correct (proof by induction).** Let v be the products, and let u_t be the vector after t rounds.

*Claim:* u_t[j] = v[j] + v[j+1] + … + v[j + 2^t − 1], with indices mod S.

- *Base, t = 0:* u₀[j] = v[j]. True.
- *Step:* round t+1 adds a copy rotated left by 2^t, so u_{t+1}[j] = u_t[j] + u_t[j + 2^t]. By the claim, the first term covers positions j to j + 2^t − 1 and the second covers j + 2^t to j + 2^{t+1} − 1. Together that is j to j + 2^{t+1} − 1. ∎

After log₂ p rounds, slot b·p covers positions bp to bp + p − 1: exactly block b. `test_induction_invariant` checks the claim numerically. The proof is about exact arithmetic; CKKS noise is measured separately.

**Zero padding.** 768 is not a power of two, so it is padded to 1024. The extra terms are 0 × 0, so the score is unchanged.

**What it saves.** For M = 1000 and d = 256:

| | Naive | Packed |
|---|---|---|
| Multiplications | 1000 | 63 |
| Rotations | 8000 | 504 |

That is 15.9 times fewer operations. Measured speedup is a separate question.

**Fairness.** The naive baseline *is* the packed code with one document per batch. Same library, parameters, query and loop.

---

## 9. The diagonal method: rotating the query instead

This goes beyond the original plan. It is the fastest method here, so know it well.

**Observation.** Packing rotates every *result*, so rotations grow with the number of documents. But all results come from the same query. Could we rotate the *query* once and reuse it?

**Idea (Halevi and Shoup).** Instead of one document per block, spread documents *diagonally*, one document per slot. Four documents (rows) of four numbers (columns):

```
D =  a0 a1 a2 a3        diagonal 0: a0 b1 c2 d3
     b0 b1 b2 b3        diagonal 1: a1 b2 c3 d0
     c0 c1 c2 c3        diagonal 2: a2 b3 c0 d1
     d0 d1 d2 d3        diagonal 3: a3 b0 c1 d2
```

Multiply diagonal k by the query rotated by k:

```
diagonal 0 × (q0 q1 q2 q3) = a0q0  b1q1  c2q2  d3q3
diagonal 1 × (q1 q2 q3 q0) = a1q1  b2q2  c3q3  d0q0
diagonal 2 × (q2 q3 q0 q1) = a2q2  b3q3  c0q0  d1q1
diagonal 3 × (q3 q0 q1 q2) = a3q3  b0q0  c1q1  d2q2
```

Add the rows. Column 1 is a·q, column 2 is b·q, and so on. Every slot is a valid score, and one ciphertext holds 4096 of them.

**Baby steps and giant steps.** That needs p − 1 rotations of the query, 255 for d = 256. Write each k as 16g + h. Compute the 16 small rotations (h = 0…15) once, combine, and then apply 15 large rotations by 16. Total 15 + 15 = **30** rather than 255. The document diagonals are pre-rotated the opposite way to compensate, which is free because they are public.

**Costs at d = 256:**

| | Packed | Diagonal |
|---|---|---|
| Multiplications | M/16 | 256 per 4096 documents |
| Rotations | 8 × M/16 | 15 + 15 per 4096 documents |
| Result ciphertexts | M/16 | 1 per 4096 documents |
| Rotation keys | 8 | 2 |

**When packed still wins.** With very few documents: the diagonal method always pays its full 256 multiplications and 30 rotations, while packed pays only for what it needs.

**In the code:** [diagonal_search.py](src/ciphersearch/diagonal_search.py), `pack_diagonal` in [packing.py](src/ciphersearch/packing.py).

---

## 10. Matryoshka embeddings

An embedding model turns text into a vector so that similar meanings point in similar directions. Matryoshka models are trained so that the *first* numbers carry the most meaning: the first 256 of 768 already form a usable embedding. An ordinary model gives no such guarantee.

**Recipe** (from the model's documentation): mean-pool, layer-normalize, keep the first d numbers, then scale to length 1. The last step must come after truncation, because cutting a unit vector makes it shorter.

**Why it helps twice.** Halving d doubles the documents per ciphertext *and* removes one rotation round.

**Two kinds of error; do not mix them up.**

| | Cause | Measured by |
|---|---|---|
| Numerical error | CKKS noise | Encrypted versus plaintext at the *same* d |
| Semantic loss | Throwing numbers away | Recall and nDCG against human labels, no encryption |

A 64-dimension search can agree perfectly with its plaintext version and still return poor documents.

**In the code:** [embeddings.py](src/ciphersearch/embeddings.py).

---

## 11. Client and server

Two separate programs. The client ([client.py](src/ciphersearch/client.py)) creates keys, encrypts and decrypts. The server ([server.py](src/ciphersearch/server.py)) holds documents and computes. What crosses the wire:

| Direction | Contents | How often |
|---|---|---|
| Client → server | Rotation keys | Once |
| Client → server | Encrypted query | Every query |
| Server → client | Encrypted scores | Every query |

**Why tests and not just a promise?** Two classes in one program could share the key by accident. Here the server is a different process that never receives the key, and [test_client_server.py](tests/test_client_server.py) inspects every byte the client sends.

**Two tricks that shrink traffic.** *Seeded encryption:* half of a fresh ciphertext is random, so send the 64-byte seed instead. *Modulus switching:* before replying, the server drops a prime the client does not need.

---

## 12. What is and is not secure

Full version: [SECURITY.md](SECURITY.md). Know these four cold.

1. **Privacy is not integrity.** The server cannot read the query, but it can lie about the answer. FHE does not detect that. Proofs (SNARKs), the other half of this course, would. Version 2 adds partial, probabilistic checks (section 15).
2. **Never send decrypted scores back.** A decrypted CKKS value contains the encryption noise, which acts as an equation about the secret key. Li and Micciancio showed this can leak the whole key.
3. **What you do next can leak.** Downloading the top document from the same server reveals the result.
4. **Cluster pruning (IVF) leaks.** Asking the server to search only cluster 7 tells it the topic.

---

## 13. Concept to code

| Concept | File | Function |
|---|---|---|
| Parameters and the 128-bit check | `config.py`, `ckks_backend.py` | `CkksParams`, `Evaluation.__init__` |
| Encoding | `ckks_backend.py` | `Evaluation.encode` |
| Keys, encryption, decryption | `client.py` | `ClientCrypto` |
| Plaintext multiplication, rescaling, rotation | `ckks_backend.py` | `multiply_plain`, `rescale`, `rotate` |
| Padding and packing | `packing.py` | `pad_embedding`, `pack_query`, `pack_document_batch` |
| Rotate-and-add | `packed_search.py` | `encrypted_batch_dot_product` |
| Reading valid slots | `packing.py` | `extract_block_scores` |
| Naive baseline | `naive_search.py` | `NaiveIndex` |
| Diagonal method | `diagonal_search.py` | `DiagonalIndex.evaluate` |
| Predicted operation counts | `packing.py` | `theoretical_counts` |
| Observed operation counts | `ckks_backend.py` | `OpStats` |
| Matryoshka truncation | `embeddings.py` | `truncate` |
| Recall and nDCG | `metrics.py` | `recall_at_k`, `ndcg_at_k` |

---

## 14. Mock oral defense

Cover the answers.

**Numbers worth memorizing** (256 dimensions unless stated; details in [the report](report/draft.md)):

| What | Number |
|---|---|
| One query over 10,000 documents: naive / packed / diagonal | 43 s / 2.7 s / 0.11 s |
| Packing speedup, measured / predicted (1,000 documents) | 16.0× / 15.9× |
| Packing speedup against a naive baseline with its own best parameters | 8× |
| Encrypted top ten equal to plaintext top ten | 500 of 500 searches |
| Largest score error | about 4 × 10⁻⁶ |
| Quality lost from 768 to 256 dimensions | 5% of nDCG@10 |
| Share of packed query time spent rotating | 87% |
| Upload per query / download for 5,000 documents (packed, diagonal) | 163 KB / 41 MB, 262 KB |

**Basics**

**1. What does your system do, in one breath?**
It lets you search public documents on someone else's server without the server learning your query, by computing similarity scores on an encrypted query vector.

**2. How can a server compute on something it cannot decrypt?**
Because encryption preserves structure. A ciphertext satisfies c₀ + c₁s = m + e. Multiplying both parts by a public p multiplies the hidden m by p, and adding ciphertexts adds the messages. The server follows those rules without learning m.

**3. Why CKKS rather than BFV or BGV?**
Embeddings are real numbers and scores only need to be approximately right, which is what CKKS is for. BFV would also work if embeddings were rounded to integers, and its answers would be exact.

**4. What hardness assumption do you rely on?**
Ring-LWE: random linear equations over a polynomial ring with small errors look random. Also circular security, because rotation keys encrypt the secret key under itself.

**5. How do you know it is 128-bit secure?**
I do not prove it. N = 8192 with a 200-bit modulus is under the 218-bit limit in the HomomorphicEncryption.org tables, and SEAL enforces that limit.

**6. Slots and coefficients: what is the difference?**
Coefficients are the stored numbers; slots are the polynomial's values at N/2 chosen points. Multiplying polynomials multiplies slots pairwise, but it mixes coefficients.

**7. Why does CKKS give approximate answers?**
Rounding during encoding, plus encryption error that is never removed. It behaves like floating point.

**Design**

**8. Why normalize first?**
It turns cosine similarity into a dot product, so there is no encrypted division or square root.

**9. What is the multiplicative depth, and why?**
One. All products come from the fresh query in parallel, and then they are only added.

**10. Why no bootstrapping?**
It refreshes ciphertexts that have run out of levels. At depth one we never run out.

**11. Why no relinearization?**
That is only needed after ciphertext × ciphertext, which creates an s² term. Our documents are plaintext.

**12. Why is rotation expensive?**
It changes which key the ciphertext is encrypted under, and switching back (key switching) means decomposing the ciphertext and multiplying by a large rotation key.

**13. Why log₂ p rotations?**
Each round doubles how many values a slot has absorbed.

**14. Why only read every p-th slot?**
Rotate-and-add sums p consecutive slots from each starting point. Only block starts line up with one document; the rest straddle two.

**15. Does padding 768 to 1024 change results?**
No, it adds zeros. It does waste a quarter of the slots, which is why 768 costs more than its size suggests.

**16. Prove packing is correct.**
Induction: after t rounds slot j holds the sum of 2^t products starting at j. (Write out the step from section 8.)

**17. Is your naive baseline a straw man?**
It is the same code with one document per ciphertext, so the comparison isolates packing. I also measured naive search tuned independently in a smaller ring, where it is about four times faster. Packing is then 8 times faster instead of 16, so quote both comparisons.

**Hard questions**

**18. Your computation is linear in the query. Why use FHE at all?**
Fair. A linearly homomorphic scheme is enough, and Tiptoe (SOSP 2023) does private web search that way, with fast plain matrix multiplication but a large download prepared in advance. CKKS gives real-number arithmetic, small messages and no such hint, and it can be extended to secret × secret work such as encrypted documents. For this exact workload at large scale, I would expect a Tiptoe-style design to win on throughput.

**19. Why does the diagonal method beat packing?**
Rotations dominate. Packing rotates once per batch of results; the diagonal method rotates the query once and reuses it for every document.

**20. Did you invent it?**
No. It is Halevi and Shoup's matrix-vector method with baby-step/giant-step. My contribution is implementing it, integrating it, and measuring it against block packing on a real retrieval task.

**21. Is there any way to use no rotations at all?**
Yes. Encrypt each query number in its own ciphertext, repeated across all slots; the server then only multiplies and adds. But the client uploads d ciphertexts instead of one. Rotations are what we pay for a small upload.

**22. Your speedup is not exactly the operation-count ratio. Why?**
Naive and packed run the same operations per ciphertext, so *server time* should track the ratio closely. Total time also includes fixed costs such as encrypting the query, which do not shrink.

**23. What does the server still learn?**
When you search, how often, message sizes, the method and dimension, and anything you do afterwards such as fetching a document.

**24. Could the server cheat?**
Yes, undetected. It could return wrong scores. Preventing that needs verifiable computation, for example a SNARK that the homomorphic evaluation was done correctly, which is expensive today.

**25. What happens if the client returns scores to the server?**
It could expose the secret key. Decrypted CKKS values reveal the noise (Li and Micciancio). The fix is to add fresh, larger noise before releasing anything.

**26. Are rotation keys safe to publish?**
Yes, under circular security. They let the server rotate ciphertexts, not read them.

**27. Does encrypting twice give the same ciphertext?**
No. Encryption uses fresh randomness, so the server cannot even tell that you repeated a query. Testing this is a sanity check, not a proof.

**28. Why did you choose the embedding dimension you did?**
From measurements: 256 dimensions costs 5% of nDCG and makes packed search 5 times faster than 768. Going down to 64 costs 24%, which is too much. Notice that the best choice depends on the method, because the dimension saves packed search much more than diagonal search in absolute time.

**29. Are your retrieval scores comparable to the BEIR leaderboard?**
The main benchmark uses 5,000 documents instead of 57,638, so there are fewer wrong answers to find and the scores come out higher. They are only used to compare dimensions with each other.

**30. What would you do with another month?**
Prove the server's work correct, replace the "fetch the document" step with private information retrieval, and compare against a Tiptoe-style linear scheme.

---

# Part II: Version 2, integrity

Sections 15 to 17 cover the integrity extension. Read [report/verification_extension.md](report/verification_extension.md) for results and [report/soundness_analysis.md](report/soundness_analysis.md) for proofs. Each topic below follows the same pattern as before: the problem, the idea, a small worked example, and where it lives in the code. The numbers in the worked examples are checked by tests (`tests/test_randomized_audit.py::test_learning_guide_example` and the Go tests in `experiments/polynomial_proof/circuits`).

**New symbols**

| Symbol | Meaning | Value here |
|---|---|---|
| D | M × d matrix of normalized document vectors | 5000 × 256 |
| y | decrypted score vector the client receives | length M |
| r | secret challenge vector, entries in (−1, 1) | length M |
| w | preprocessed vector rᵀD | length d |
| ρ | residual rᵀy − w·q | one number |
| τ | tolerance | 5.9·10⁻⁵ (diagonal), 3.1·10⁻⁴ (packed) |
| k | challenges per response | 4 |
| η | honest CKKS error, y − Dq | about 10⁻⁷ per score |
| e | a cheating server's error | anything |

---

## 15. Thirty ideas behind version 2

### Why integrity at all

**1. Encryption does not make computation correct.** CKKS guarantees that the server cannot *read* the query. It says nothing about whether the server *computed* what it was asked to. The server can add a constant to any encrypted score without the secret key: `add_plain` is a public operation. In `tests/test_tampering.py::test_server_can_shift_one_hidden_score_without_the_key`, the server adds exactly 0.25 to document 9's encrypted score. The client decrypts it as a perfectly valid-looking ciphertext. Privacy and integrity are separate properties, and v1 had only the first.

### Hashes, commitments, Merkle trees

**2. A cryptographic hash function** maps any input to a short fixed-size digest (32 bytes for SHA-256), and is fast to compute. Changing one character changes the digest completely:
- SHA-256("CipherSearch") = `55765eff…1cd2bee6`
- SHA-256("CipherSearcH") = `1353aeae…e0a0b8a6`

We never implement SHA-256 ourselves; we use Python's `hashlib`.

**3. Collision resistance** means nobody can find two different inputs with the same digest. Collisions must exist, since there are infinitely many inputs and only 2²⁵⁶ digests. But finding one by brute force takes about 2¹²⁸ tries (the birthday bound), and no faster method is known for SHA-256. Everything the Merkle tree guarantees reduces to this assumption.

**4. A commitment** is a sealed envelope. You publish c = Commit(m) now and reveal m later; anyone can check that the reveal matches c. Example with a 16-byte random salt s: Commit(100) = SHA-256(s ‖ "100") = `efecc719…`. Committing to 101 with the same salt gives `54bdc977…`. The salt has a fixed length, so the boundary between salt and message is unambiguous.

**5. Binding and hiding.**
- *Binding*: after committing, you cannot open to a different value. That needs collision resistance.
- *Hiding*: the commitment reveals nothing about the value. That needs the random salt; without it, anyone could hash 100, 101, 102, … and compare.

Our Merkle root is **binding but not hiding**. Hiding is unnecessary because the documents are public. The MiMC commitment in the optional SNARK circuit uses a salt because there the plaintext is private.

**6. How a Merkle tree works.** Hash each record into a leaf, then hash pairs upward until one root remains. Four records A, B, C, D:

```
leaf_i  = SHA-256(0x00 ‖ record_i)          A → c00b4d3c…, B → 87afe608…, C → b563a5e6…, D → 08a2afec…
H_AB    = SHA-256(0x01 ‖ leaf_A ‖ leaf_B)
H_CD    = SHA-256(0x01 ‖ leaf_C ‖ leaf_D)
root    = SHA-256(0x01 ‖ H_AB ‖ H_CD)
```

The 0x00 and 0x01 prefixes (domain separation) stop anyone from presenting an internal node as if it were a record. To prove that C is at index 2, send its siblings along the path: [leaf_D (on the right), H_AB (on the left)]. The verifier recomputes leaf_C, then H_CD, then the root, and compares. With an odd count, RFC 6962 promotes the unpaired node unchanged. It never duplicates it, because duplication lets two different lists share a root (CVE-2012-2459). Code: `commitments/merkle.py`: `hash_leaf`, `hash_parent`, `MerkleTree.prove`, `verify_membership`. The expected left/right pattern comes from `path_shape(index, size)`, not from the server.

**7. Why proofs are logarithmic.** Each level halves the number of nodes, so a tree over M leaves has about log₂ M levels and a proof has one sibling per level:

| Records | Siblings (max) | Proof size |
|--:|--:|--:|
| 4 | 2 | 64 B |
| 5,000 (FiQA) | 13 | 416 B |
| 10,000 | 14 | 448 B |
| 1,000,000 | 20 | 640 B |

The FiQA row is measured (4 µs to verify); the 1,000,000 row is arithmetic (2²⁰ ≈ 10⁶).

**8. Why the root must come from somewhere trusted.** A proof shows "this record is in the tree with root R". If the server also supplies R, it can build a tree over whatever database it likes, and every proof will check. So the trusted preprocessing computes the manifest. It contains the root, the size, the model, the version and the derivation rule. The client *pins* its SHA-256 digest, obtained out of band, like a fingerprint. At connection time the client recomputes the server's manifest digest and refuses to continue if it differs (`commitments/manifest.py::load_pinned`; `test_stale_manifest_rejected_by_pin`).

**9. Why membership proofs cannot prove a complete search.** A proof says "record 42 is in the database". It does not say "record 42 is among the ten best" or "no better record exists". A server could return ten genuine, perfectly authenticated records that are not the top ten. Proving a top-k is complete would need a proof about *all* M scores. Only the audit (topics 10–17) says anything about the scores, and only probabilistically.

### Probabilistic verification

**10. Probabilistic verification** means accepting a small, quantified chance of being fooled in exchange for a much cheaper check. Testing a few random spots on a long wall is enough to catch a painter who skipped large patches. A painter who skipped one square centimetre might slip through, and the analysis says how likely that is.

**11. Why a random linear combination catches wrong answers.** Correct scores satisfy y = Dq. Multiply both sides by any row vector r: rᵀy = rᵀ(Dq) = (rᵀD)q = w·q. A worked example, which is also a test:

```
D = [[1,2],[3,4],[5,6]],  q = (2,3)      →  y = Dq = (8, 18, 28)
r = (2,1,3)                              →  w = rᵀD = (2+3+15, 4+4+18) = (20, 26)
check:  rᵀy = 16 + 18 + 84 = 118   and   w·q = 40 + 78 = 118     residual 0   ✓
wrong answer y' = (8, 20, 28):  rᵀy' = 120,  residual = 2                     ✗ caught
```

A wrong answer y = Dq + e passes only if rᵀe = 0. If r is random and the server picked e without knowing r, that is unlikely: with r_j uniform on (−1, 1) and e nonzero at index j, Pr[r_j e_j lands within τ of what the rest needs] ≤ τ/|e_j|.

**12. Why a known challenge is useless.** If the server knows r = (2, 1, 3), it picks e orthogonal to r, for example e = (1, −2, 0): r·e = 2 − 2 + 0 = 0. The wrong answer y = (9, 16, 28) passes perfectly. A fresh r' = (1, 1, 1) gives r'·e = −1 and catches it (`test_orthogonal_error_escapes_a_known_challenge`). We measured this at full scale: 200 of 200 orthogonal corruptions passed the leaked challenge and 199 or 200 of 200 failed a fresh one. Reusing a challenge and letting the server see the outcome is almost as bad: an adaptive server found an accepted corruption in 29 of 30 runs. Hence the rules: challenges are secret, single-use, from `os.urandom`, and never logged.

**13. Soundness and completeness.**
- *Completeness*: an honest answer is accepted. Ours fails with probability at most δ = 2⁻³⁰ per challenge, if the error model holds.
- *Soundness*: a wrong answer is rejected. Ours accepts a wrong answer with probability at most (τ/‖e‖∞ + 2⁻⁵³)ᵏ.

A useful check needs both; "accept everything" is complete but not sound. Example with the diagonal method: τ = 5.9·10⁻⁵ and one score off by 10⁻³ give per-challenge acceptance ≤ 0.059. With k = 4 that is 0.059⁴ ≈ 1.2·10⁻⁵. The measured detection was 94% with k = 1 (theory 94.1%) and 100% of 400 with k = 4.

**14. Why approximate CKKS complicates this.** Freivalds' original check works over exact numbers (a finite field), where an honest answer gives residual *exactly* 0. CKKS adds small errors η, so even an honest y gives ρ = rᵀη ≠ 0, about 10⁻⁵ in size. The client cannot demand ρ = 0; it must accept |ρ| ≤ τ. Any manipulation smaller than τ is then indistinguishable from honest noise. Our measurements: one score changed by 10⁻⁵ is never detected, and 10⁻⁴ is detected 39% of the time (diagonal, k = 1). This is why the finite-field guarantee does not transfer.

**15. Why a numerical tolerance, and how we chose it.** ρ = rᵀη = Σ r_i η_i is a sum of M independent bounded terms. Hoeffding's inequality says such a sum rarely exceeds ‖η‖₂ · √(2 ln(2/δ)). With δ = 2⁻³⁰ the factor is 6.56. We do not know ‖η‖₂ in advance, so we *measured* it:
- per-score RMS error on calibration queries under three key sets, maximum over the runs;
- doubled for safety;
- times √M.

Diagonal, M = 5,000: τ = √5000 × 1.275·10⁻⁷ × 6.56 ≈ 5.9·10⁻⁵. It was then tested on *different* queries with *fresh* keys: 0 false rejections in 24,000 checks, and the largest |ρ|/τ was 0.16. The tolerance was fixed before any attack experiment ran. Code: `verification/tolerance.py::ToleranceModel`, `calibrate_error_rms`.

**16. What offline preprocessing buys.** Computing w = rᵀD costs M·d multiply-adds, as much as the search itself. It is done once, ahead of time, by someone trusted who has D. The client then keeps only the 32-byte seed for r and w (8d bytes): **2,080 bytes per challenge** at d = 256, regardless of M. Without preprocessing, the client would need all of D (5.1 MB) to check anything. Code: `verification/challenge_pool.py::prepare_audit_challenges`, `scripts/trusted_setup.py`.

**17. How the online cost becomes O(M + d).** Online the client computes rᵀy (M multiply-adds) and w·q (d multiply-adds). For M = 5,000 and d = 256 that is 5,256 per challenge, against 1,280,000 to recompute Dq. That is the *operation count*. Measured *time* is a different story. Regenerating r from its seed with SHAKE-256 also costs O(M) and is slow in Python, so with k = 4 the seeded audit took 172 µs, while NumPy recomputed Dq in 17 µs. Storing r instead takes 5.3 µs but 8M more bytes. Lesson: an operation count is not a latency measurement (Figure C).

**18. What the verifier must hold:**
- the query q, which it has anyway;
- the decrypted scores y;
- for each challenge, the seed (to regenerate r) and w;
- the tolerance τ;
- the pinned manifest digest, and the binding that ties challenges to that database.

It does **not** need D. Without trusted preprocessing it has no w, and the audit is impossible.

**19. Why the audit is not a zero-knowledge proof.** A zero-knowledge proof is a message from a prover that convinces a verifier while revealing nothing else. In our audit nobody proves anything. The *client* runs a private test using secrets the server never sees, and there is nothing to hide from the client, since it already has q and y. It is also not *publicly verifiable*: a third party without r cannot check it. It is a private, randomized spot-check, closest in spirit to Freivalds' algorithm and to designated-verifier schemes.

### SNARK vocabulary (optional experiment)

**20. An arithmetic circuit** is a computation written using only additions and multiplications over a field, like a spreadsheet whose cells may only add or multiply. The statement "c = a·b mod 17" becomes the cells: product = a·b, and product = 17·quot + c.

**21. R1CS constraints.** A rank-1 constraint system is a list of equations, each of the form (linear combination) × (linear combination) = (linear combination). Additions are free, and every multiplication costs one constraint. Our circuit has one constraint per product a_i·b_j, which is N² of them, plus range-check bits. Measured: 1,300,480 constraints at N = 1024, of which 1,048,576 = 1024² are the products.

**22. A witness** is the full set of values that makes every constraint true, including private helper values the verifier never sees. For 5 · 7 mod 17: 35 = 2 · 17 + 1, so c = 1 and the witness includes quot = 2.

**23. Public inputs** are the parts of the statement the verifier knows and checks against: here a, b and c. A proof verifies only together with *the same* public inputs. Change c and the same proof fails (`TestGroth16RoundTrip`).

**24. What a SNARK proves.** "I know a witness that satisfies this circuit with these public inputs." The proof is Succinct (164 bytes, verified in 0.6–1.0 ms for every N we tried), Non-interactive, and an ARgument of Knowledge, meaning it is sound against computationally bounded provers. Groth16 also needs a trusted setup. Ours is a single-party development setup, so whoever ran it could forge proofs.

**25. Why polynomial rings matter for FHE.** A CKKS ciphertext is a pair of polynomials in R_Q = Z_Q[X]/(X^N + 1), with N = 8192 here. Every homomorphic multiplication by a plaintext is a polynomial multiplication in that ring. If you wanted to *prove* that the server computed correctly, the basic step to prove would be this ring multiplication, repeated thousands of times.

**26. Negacyclic multiplication.** In R_Q, X^N = −1, so terms of degree N or more wrap around with a **minus** sign. With N = 2 and Q = 17:

```
(1 + 2X)(3 + X) = 3 + X + 6X + 2X² = 3 + 7X + 2X²
X² = −1:        = 3 + 7X − 2 = 1 + 7X
```

Also X · X = X² = −1 ≡ 16 (mod 17). Code: `experiments/polynomial_proof/reference.py::negacyclic_mul`.

**27. Why modular arithmetic needs range constraints.** The SNARK checks equations modulo its own prime r ≈ 2²⁵⁴, not modulo Q = 17. Without care the prover can cheat. Take 5 · 7 = 35:
- c = 18, quot = 1 also satisfies 35 = 17·1 + 18, but 18 is not a residue mod 17;
- c = −16 (the field element r − 16), quot = 3 satisfies 51 − 16 = 35 in the field.

The circuit blocks both by proving 0 ≤ c ≤ Q − 1. It checks that c *and* Q − 1 − c both fit in a few bits; a "negative" field element needs about 254 bits. It also adds an offset that is a multiple of Q, so the negacyclic sums are never negative, and it refuses any parameters where the numbers could reach r. Then field equality really means integer equality. Both cheats above are tests in `polymul_test.go` (`TestRejects`, `TestNegativeWrapDeterministic`).

**28. Why proving full CKKS is hard.** Measured: one N = 1024 product with a 32-bit Q takes 1.3M constraints, 1.35 s to prove, 23.5 s of setup, a 176 MB proving key and 2,375 MB of memory. CKKS uses N = 8192: about 64 times more constraints per product (an estimate, not run). The modulus is several 40–60-bit primes, and a diagonal query does 512 plaintext products and 45 rotations, each rotation including key switching. On top of that, CKKS is approximate, so "correct" itself must be defined with tolerances. Research systems (Rinocchio, Fiore–Gennaro–Pastro, the CRYPTO 2025 work on approximate schemes) design proof systems for this. A naive circuit is far too slow.

### Putting it together

**29. Privacy and verifiability complement each other.**
- CKKS answers "can the server see my query?" (no).
- The Merkle tree answers "is this the document I think it is?" (yes, if the root is trusted).
- The audit answers "are these scores right?" (probably, if wrong by more than τ).

None of them answers another's question. They also interact. Checking can *leak*: fetching records reveals indices, and a visible rejection is a signal a malicious server can use against CKKS. That is why the client re-keys after rejecting.

**30. What the project actually guarantees:**
- **Query privacy** against an honest-but-curious server, under Ring-LWE, as long as decrypted scores never return to the server.
- **Record authenticity**: a fetched record is in the pinned snapshot, under SHA-256 collision resistance, given a trusted manifest digest.
- **Score integrity, probabilistically**: an error e chosen independently of the secret challenges passes k challenges with probability at most (τ/‖e‖∞ + 2⁻⁵³)ᵏ, given trusted preprocessing.

Not guaranteed:
- correctness below the noise floor;
- defence against a server that learns challenges;
- a complete top-k;
- confidentiality against an actively malicious server;
- metadata privacy;
- any proof of the CKKS computation.

---

## 16. Concept to code (version 2)

| Concept | File | Function |
|---|---|---|
| Canonical, length-prefixed record | `commitments/serialization.py` | `DocumentRecord.encode`, `field`, `embedding_bytes` |
| Leaf and node hashes with domain separation | `commitments/merkle.py` | `hash_leaf`, `hash_parent` |
| Tree, proof, proof shape from (index, size) | `commitments/merkle.py` | `MerkleTree.prove`, `path_shape`, `verify_membership` |
| Manifest, digest, pinning | `commitments/manifest.py` | `DatabaseManifest.digest`, `load_pinned` |
| Checking a fetched record | `commitments/manifest.py` | `verify_record` |
| Matryoshka derivation from the committed 768-d vector | `commitments/manifest.py` | `derive_dimension` |
| Challenge from a seed (SHAKE-256) | `verification/challenge_pool.py` | `expand_challenge` |
| Offline w = rᵀD, single-use pool, ledger | `verification/challenge_pool.py` | `prepare_audit_challenges`, `compute_preprocessed_vector`, `ChallengePool.take` |
| Hoeffding tolerance, floating-point bound | `verification/tolerance.py` | `ToleranceModel.threshold`, `fp_error_bound`, `gamma` |
| Residual and audit | `verification/randomized_audit.py` | `calculate_verification_residual`, `verify_result`, `Auditor.audit` |
| Structure and range checks before the audit | `verification/randomized_audit.py`, `security/authenticated_search.py` | `validate_scores`, `_structure_problem` |
| Trusted setup | `security/authenticated_search.py`, `scripts/trusted_setup.py` | `trusted_setup` |
| Authenticated search, re-key on rejection | `security/authenticated_search.py` | `AuthenticatedSearchClient.search`, `_reject`, `fetch_records` |
| Ciphertext tampering with public keys only | `security/adversary.py` | `add_to_scores`, `drop_last`, `swap`, `modified_database` |
| Malicious server (experiments and demo only) | `security/malicious_server.py` | `MaliciousSearchServer` |
| Negacyclic reference, bounds, witness | `experiments/polynomial_proof/reference.py` | `negacyclic_mul`, `bounds`, `witness` |
| Circuit: range check, offset, quotient equation | `experiments/polynomial_proof/circuits/polymul.go` | `rangeCheck`, `assertNegacyclic`, `NewParams` |

---

## 17. Mock oral defense (version 2)

**Numbers worth memorizing** (FiQA, 5,000 documents, d = 256)

| What | Number |
|---|---|
| Merkle proof for 5,000 records / verify time | 13 siblings (416 B) / 4 µs |
| Tolerance τ, diagonal / packed | 5.9·10⁻⁵ / 3.1·10⁻⁴ |
| False rejections, honest held-out results | 0 of 54,000 checks |
| One score off by 10⁻³, detected (diagonal), k = 1 / k = 4 | 94% / 100% |
| Same, packed | 69% / 99% |
| Smallest change into the top 10, detected with k = 4 (diagonal / packed) | 97% / 77% |
| Client storage per challenge | 2,080 B |
| Added latency for audit plus 10 records, diagonal search | about 1.1 ms on 72 ms |
| SNARK for one N = 1024 product | 1.3M constraints, 1.35 s to prove, 164 B proof |

**1. Doesn't encryption already protect the result?**
It protects its *secrecy*, not its *correctness*. The server can add 0.25 to a document's encrypted score using only public operations. We do exactly that in a test, and in the demo with `--simulate-tampering`.

**2. What does a Merkle proof prove, exactly?**
That this record, with its text, id, embedding hash, model, version and index, is in the snapshot whose manifest digest I pinned. It does not prove the ranking is right, that nothing was left out, or that the document is true.

**3. Why not let the server send you the root?**
Then the server picks the database. A root only means something if it reached me through a channel the server does not control. So the client pins the manifest digest from trusted preprocessing.

**4. Why prefix leaves with 0x00 and nodes with 0x01?**
Domain separation. Otherwise a 64-byte internal node (two child hashes) could be passed off as a leaf record, giving a "proof" for a record that does not exist.

**5. What happens with an odd number of documents?**
The unpaired node moves up unchanged (RFC 6962). Duplicating it, as Bitcoin did, lets two different lists share a root (CVE-2012-2459). The verifier derives the proof's shape from the index and the pinned size, so the server cannot choose it.

**6. Explain your audit in thirty seconds.**
Offline, someone trusted picks a secret random vector r and stores w = rᵀD. Online, I check that rᵀy ≈ w·q. Correct scores satisfy it up to CKKS noise; a wrong score vector satisfies it only if its error happens to be nearly orthogonal to a random r I never revealed.

**7. Is that Freivalds' algorithm?**
It is the same idea, a random projection checking a linear map, but not the same algorithm. Freivalds works over exact arithmetic, where the residual must be exactly 0 and the error probability is at most 1/|S|. Ours is approximate. It needs a tolerance, and the guarantee is τ/‖e‖∞ per challenge, which says nothing for errors below τ.

**8. Where does τ come from, and could you have tuned it to look good?**
Hoeffding's bound times an error level measured on calibration queries, doubled for safety. It was fixed before any attack experiment. Evaluation used different queries and fresh keys, and adversarial data was never used to choose τ.

**9. Did the calibration ever fail?**
Yes. One packed evaluation key set had 3.7 times the calibration's largest error, so the completeness bound formally did not apply to those queries. Nothing was falsely rejected, because the largest |ρ|/τ was 0.61, but I report it. The cause is unknown.

**10. What is the smallest attack you catch?**
About τ: 6·10⁻⁵ (diagonal) or 3·10⁻⁴ (packed) for a single score, with probability rising to near 1 by 10⁻³ at k = 4. Below 10⁻⁴ we cannot distinguish cheating from CKKS rounding. That is a limit of any tolerance-based check.

**11. Does that matter for search?**
Somewhat. Promoting a random document to first place needs a change of about 0.1, which is always caught. Nudging a document just into the top ten needs only about 1.5·10⁻³, and is caught 97% (diagonal) or 77% (packed) of the time with k = 4. Lower CKKS noise means a stronger audit.

**12. What if the server learns r?**
It adds an error orthogonal to r and passes every time. We demonstrated this: 200 of 200 passed. So r is generated from `os.urandom`, stays on the client, is used once, and is never logged.

**13. And if you reuse r but don't tell the server?**
Any observable reaction leaks a bit. With accept/reject feedback on a reused r, an adaptive server found a passing corruption in 29 of 30 runs, after a median of a few hundred to a few thousand tries. Single-use challenges prevent this.

**14. Is rejecting dangerous in itself?**
Yes. CKKS is not secure against chosen ciphertexts, and "did the client reject?" is a decryption-dependent signal. After a rejection the client throws away its keys and starts a new session, so feedback never accumulates against one key. That limits the damage but does not hide the rejection.

**15. Is the audit faster than recomputing Dq?**
Not usually, in time. With k = 4, regenerating r makes the audit slower than NumPy except at the largest size we tried (M = 10,000, d = 768). Its advantage is memory: 2 KB per challenge instead of the whole database. The O(M + d) count is theory; Figure C shows the measured times.

**16. Is this a zero-knowledge proof or a SNARK?**
Neither. Nobody proves anything to anybody. The client runs a private test with secrets. It is not publicly verifiable, and there is nothing to hide from the client.

**17. What does your SNARK prove?**
That c = a·b in Z_Q[X]/(X^N + 1) for given a, b and c, with toy N and a toy single prime Q. Nothing about SEAL ciphertexts, rotations, rescaling or the real server. The setup was single-party and is insecure.

**18. Why not just write `a*b == c` in the circuit?**
The circuit's arithmetic is modulo a 254-bit prime, not modulo Q. I range-check every coefficient from both sides and write the reduction as an integer equation that provably stays below the field size. Two cheats that satisfy the field equation, an unreduced c + Q and a "negative" field element, are rejected in the tests.

**19. Could you prove the whole search with it?**
Not this way. Scaling the measured N = 1024 circuit gives about 83M constraints for one 8192-coefficient product modulo one prime. A query needs thousands of such products plus key switching. That is an estimate; I did not run it. Real systems need NTT-friendly circuits and proof systems designed for ring and approximate arithmetic.

**20. What does `--verify` cost in privacy?**
Fetching records tells the server which ones I looked at, which v1 avoided by keeping texts locally. The server logs the indices so this is visible. Private information retrieval would fix it.

**21. What is genuinely new here?**
None of the primitives. The contribution is integrating them with encrypted search, analysing the audit when the arithmetic is approximate, and measuring everything on real CKKS outputs, including where it fails.

---

# Part III: Version 3, affordable agent infrastructure

Version 3 asks a systems question instead of a cryptographic one: given the tools from v1 and v2, which tool should an AI agent use for which task, and what does it cost? The paper draft is `paper/main.pdf`. Every number below is in `paper/tables/numbers.tex`.

## 18. Ideas behind version 3

### Four architectures, one question: who sees what?

- **A, conventional.** The provider embeds and searches your text. It sees everything about the query.
- **B, local.** Your device embeds and searches. Nobody else sees anything. This is cheap whenever the data fits on the device.
- **C, CipherSearch.** The provider computes encrypted scores (v1). It learns nothing about the query until you fetch records *by index*. Then it learns which records you wanted, and that usually reveals the topic.
- **D, CipherSearch + PIR.** The records are fetched with private information retrieval, so the indices are hidden too.

The point of `fig02_exposure` and `tab:exposure` is that "private" is not one property. Ask which party sees which item.

### Why PIR uses BFV, not CKKS

A record is bytes, and it must come back bit-for-bit. CKKS is approximate: 0.1234567 might come back as 0.1234569. That is fine for similarity scores and useless for a document. BFV computes exactly modulo a plaintext modulus t, so a byte value survives exactly as long as the noise stays under its bound. The client checks the remaining noise budget on every reply (at least 10 bits in all our runs).

**Tiny example.** Take four records with one slot each: A = [7, 3, 9, 4]. To fetch record 2, encrypt the one-hot vector e = [0, 0, 1, 0]. The server computes Σ_c A_c·e_c = 7·0 + 3·0 + 9·1 + 4·0 = 9 under encryption. It touched every record and cannot tell which one was selected, because encryptions of [0,0,1,0] and [1,0,0,0] are indistinguishable (IND-CPA). In the real system each "record" is a column of 4,096 slots holding 3 bytes each, and the sum is computed with the same baby-step/giant-step diagonal trick as v1 search.

### Padding

If record 17 were 400 bytes and record 18 were 12,000 bytes, the reply size would reveal which one you fetched. Every FiQA record is therefore padded to 12,288 bytes. Padding costs 7.3× in storage. NTT form costs another 21.3× (4 primes × 8 bytes per coefficient, one row of 3-byte slots used). Rounding the last chunk up to the period costs 1.46×. Together that is 228×: 1.91 GB of server state for 8.4 MB of records.

### Downloading is a private retrieval scheme too

If the corpus is public and you may copy it, download it once (19.7 MB for FiQA) and search locally. The provider learns only that you downloaded it. One PIR fetch moves about 319 KB, as much as about 192 FiQA records. So for small corpora, one PIR *query* (five fetches) already moves more data than the whole corpus. PIR is for corpora you cannot copy (licensed), cannot store, or that change constantly.

### Privacy as a constraint, cost as the objective

The router does not compute "privacy score × weight + cost". It does this:

1. Escalate sensitivity using local rules (never lower it).
2. Remove every architecture under which the provider would observe something the task forbids.
3. Remove those that cannot run the task, or that miss the latency or quality bounds.
4. Among the rest, pick the cheapest. If none is left, **hold** the task.

Cost can never buy back privacy, because privacy is not on the same scale. A held task is the honest answer when no option satisfies the constraints. In our runs, hidden-access tasks were held under the 5 s budget because D measured 5.45 s.

### The cost model, worked example

Per query, cost = server CPU-hours × $0.03625 + GB downloaded × $0.09 + client kWh × $0.1802. For C on FiQA: 71.4 ms of provider CPU is 71.4/3.6×10⁶ h × $0.03625 ≈ $7.2×10⁻⁷. Downloading 275 KB is 0.000275 GB × $0.09 ≈ $2.5×10⁻⁵. Client energy is negligible. Total ≈ $2.5×10⁻⁵, dominated by egress. Downloading FiQA once costs 0.0197 GB × $0.09 ≈ $0.00177, about 70 C queries. These are **modelled** numbers, not bills.

Fixed costs dominate: keeping 1.91 GB of PIR plaintexts in RAM is charged as the vCPU share of that memory, about $23.5 per month. That is about 1,800 times the hybrid's modelled monthly marginal cost.

### Encrypting the documents too (E7)

In C the document embeddings are plaintext on the server. Encrypting them makes every product ciphertext × ciphertext (relinearization needed). At 10,000 documents it was 1.9× slower (172 vs 89 ms). It needs a 125 MB upload and twice the server storage. With one key, only the key owner can search, so this is "my data on someone's disk", not a shared private database.

### Audits of the prototype itself

The emulated provider logs everything it can read. The benchmarks search the logs for query texts. Two lessons came out of doing that:

- A matcher on `json.dumps(...)` missed texts with typographic quotes, so it reported a *false "no exposure"*. Always test the auditor on the hard cases.
- A workload generator that issued the same question as public and as confidential produced a *false leak*. The provider legitimately saw the public copy.

## 19. Concept to code (version 3)

| Concept | Where |
|---|---|
| Synthetic email, memory, calendar, finance | `src/ciphersearch/workloads/synthetic.py` |
| Structured queries (SQLite) | `src/ciphersearch/workloads/structured.py` |
| Daily task mixes | `src/ciphersearch/workloads/tasks.py` |
| BFV context, padding, layout | `src/ciphersearch/pir/bfv.py`, `database.py`, `protocol.py` |
| Sensitivity, escalation, feasibility | `src/ciphersearch/agent/policy.py` |
| Cost model | `src/ciphersearch/agent/costs.py` |
| Router (argmin over the feasible set) | `src/ciphersearch/agent/router.py` |
| Emulated provider with observation log | `src/ciphersearch/agent/provider.py` |
| Client-side backends A–D | `src/ciphersearch/agent/backends.py` |
| ct×ct encrypted database | `experiments/encrypted_database/ct_ct_search.py` |
| Every paper number | `paper/make_numbers.py` → `paper/tables/numbers.tex` |

## 20. Mock oral defense (version 3)

1. **Why not use CKKS for PIR?** It is approximate, and records must be exact. BFV is exact modulo t.
2. **What does C leak that D does not?** The indices of fetched records, which usually reveal the topic.
3. **What does D still leak?** That five fetches happened, when, from whom, and the request sizes.
4. **Why pad records?** Otherwise the response size identifies the record.
5. **When is downloading better than PIR?** When the corpus may be copied and fits on the device. For FiQA, one download equals about 70 C queries or 15 D queries in modelled cost.
6. **Why is the router not an LLM?** A remote model would see the very text we are protecting. A local model could still be wrong in either direction. Rules can only raise sensitivity, and unknown tasks stay local.
7. **What happens if no architecture satisfies a task?** It is held. That happened to hidden-access tasks under the 5 s budget.
8. **Is the 4.2× cost of the hybrid vs. all-conventional meaningful?** Barely. Both are fractions of a cent per month, and fixed costs dominate. The violation count (0 vs 54) is the meaningful difference.
9. **Does private retrieval make the whole agent private?** No. A cloud LLM that receives the retrieved text sees it.
10. **What did E7 show?** Encrypting the embeddings roughly doubles evaluation time and storage. With one key it only serves the key owner, and at personal scale local search is faster anyway.
11. **Why were some runs replaced?** The first FiQA run was disturbed by memory pressure. A rule fixed in advance (replace only if steadier) chose the rerun. Both are kept.
12. **What are the two audit bugs, and why do they matter?** JSON escaping hid real exposures, and duplicated questions created false leaks. An auditor needs its own tests.
13. **Which numbers are measured and which modelled?** Measured: loopback latency, CPU, bytes, quality, audit outcomes. Modelled: WAN latency, every dollar figure, whole-day totals for single-architecture policies.
14. **What would make D affordable?** Sharing the PIR database across many users. A scheme with a smaller server representation (e.g. SimplePIR-style). Not storing plaintexts in NTT form when memory is the bottleneck.
15. **Was the hypothesis confirmed?** Partly. Selection beats encrypting everything, by a wide margin. But most privacy came from local processing. Cryptography was needed only for sensitive queries against remote data that cannot be copied.
