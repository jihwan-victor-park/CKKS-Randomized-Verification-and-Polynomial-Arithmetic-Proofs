# Learning guide

Read this to be able to explain CipherSearch without notes. Each section covers one idea: what problem it solves, how the math works, where the code is, and what can go wrong. Section 14 is a mock oral defense.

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

1. **Privacy is not integrity.** The server cannot read the query, but it can lie about the answer. FHE does not detect that. Proofs (SNARKs), the other half of this course, would.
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
