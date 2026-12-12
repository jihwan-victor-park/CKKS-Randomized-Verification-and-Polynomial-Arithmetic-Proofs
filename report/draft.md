# CipherSearch: Efficient and Auditable Privacy-Preserving Semantic Search Using Homomorphic Encryption and Cryptographic Verification

> **v2 note.** Sections 1–10 are the v1 report (query privacy and performance, RQ1–RQ4), unchanged except for this note and the pointers below. The integrity extension (RQ5–RQ8: Merkle-authenticated records, a private randomized audit of the scores, tampering experiments, and an optional SNARK for one ring multiplication) is written up in [verification_extension.md](verification_extension.md), with proofs in [soundness_analysis.md](soundness_analysis.md). Title under consideration; v1 title: *CipherSearch: Query-Private Semantic Search with CKKS*.

*Victor Park · CPSC 4410 final project · December 2026 · DRAFT*

## Abstract

Semantic search normally requires showing the query to the server. CipherSearch avoids this: the client encrypts an embedding of its query under the CKKS homomorphic encryption scheme, the server computes similarity scores against public documents on the ciphertext, and only the client can decrypt them. We build the system on Microsoft SEAL, with client and server as separate processes, and measure what makes it affordable. Three layouts are compared under the same 128-bit parameters: one document per ciphertext (naive), many documents per ciphertext (block packing), and the Halevi–Shoup diagonal method. At 256 dimensions and 10,000 documents, a query takes 43 s naively, 2.7 s packed, and 0.11 s with diagonals. Block packing's speedup matches its operation count almost exactly. Truncating Matryoshka embeddings from 768 to 256 dimensions makes packed search 5.0 times faster and diagonal search 3.4 times faster, and lowers nDCG@10 by 0.029 (5%) on a 5,000-document subset of FiQA. Encryption itself costs no quality: in all 500 encrypted searches on real data, the top ten documents matched plaintext search. Two caveats matter. A naive baseline with its own, smaller parameters runs four times faster than ours, which shrinks the headline speedups. And even the diagonal method is hundreds to thousands of times slower than plaintext search.

## 1. Introduction

A bank that searches for "semiconductor acquisition targets" reveals its strategy to whoever runs the search engine, even if every document is public. HTTPS does not help, because the server has to decrypt the query to answer it.

Fully homomorphic encryption (FHE) removes that step, since the server can compute on the query without decrypting it. Semantic search is a good fit. Text becomes a vector, relevance becomes a dot product, and CKKS [1] handles approximate arithmetic on thousands of real numbers at once. The obstacle is cost. This project asks how far that cost can be cut without hurting search quality:

- **RQ1, correctness.** Do encrypted scores and rankings match plaintext search?
- **RQ2, packing.** How much does SIMD packing save?
- **RQ3, dimension.** What do shorter Matryoshka embeddings cost in quality and save in time?
- **RQ4, combination.** How do the two interact?

None of the cryptography is new. CKKS is due to Cheon et al. [1], the diagonal method to Halevi and Shoup [2], and nested embeddings to Kusupati et al. [3]. The contribution is a working system that combines them, a controlled comparison in which only the packing changes, and measurements of time, bandwidth, numerical error and retrieval quality on one real task.

**Related work.** Tiptoe [4] provides private web search over 360 million pages with a *linearly* homomorphic scheme, using 145 core-seconds of server work and 56.9 MiB of communication per query. It matters here because our computation is also linear in the query, so CKKS is more than the task strictly needs. Section 7 returns to this.

## 2. Background

**CKKS.** Let $R_Q = \mathbb{Z}_Q[X]/(X^N+1)$. A ciphertext is a pair $(c_0, c_1) \in R_Q^2$ with $c_0 + c_1 s = m + e \pmod Q$, where $s$ is the secret key, $m$ the encoded message and $e$ a small error. Under the Ring-LWE assumption [5], the pair looks random to anyone without $s$. CKKS never removes $e$. It treats it as rounding error, so results are approximate.

A vector of $S = N/2$ real numbers is encoded as a polynomial whose *values* at chosen roots of $X^N+1$ are those numbers. These values are called slots. Evaluation at a point respects multiplication, so multiplying two polynomials multiplies all $S$ slots pairwise. This is the SIMD parallelism that packing exploits.

**Operations.** The server needs four:

- *Plaintext multiplication.* For a public polynomial $p$, $(c_0 p, c_1 p)$ encrypts $mp$. The ciphertext keeps two parts, so no relinearization is needed.
- *Rescaling.* Multiplication squares the scale $\Delta$. Dividing by one prime of $Q$ restores it and uses up one level.
- *Addition*, slot by slot.
- *Rotation.* Substituting $X \to X^{3^k}$ shifts the slots by $k$, but leaves a ciphertext under a different key. Returning to the original key takes a *key switch* with a public rotation key. This is by far the most expensive operation (Section 6.4).

**Matryoshka embeddings** [3] are trained so that any prefix of the vector is itself a usable embedding. We use nomic-embed-text-v1.5 [6], which supports 768, 512, 256, 128 and 64 dimensions. Cosine similarity equals the dot product of unit vectors, so each vector is normalized before encryption, after truncation, and no encrypted division is needed.

## 3. System architecture and threat model

![Figure 1](../results/figures/fig1_architecture.png)

*Figure 1. Architecture. Only ciphertexts and rotation keys reach the server.*

The client embeds the query locally, encrypts it, and sends it. The server multiplies the encrypted query by plaintext document vectors and returns encrypted scores. The client decrypts, ranks, and shows the results. The embedding model has to run on the client, because an embedding API would see the query. The two sides are separate operating-system processes speaking HTTP, and the server is never sent the secret key. Automated tests check that server code references no key-generation, encryption or decryption function, and that nothing the client sends contains the query.

**Threat model.** The server is *honest but curious*: it follows the protocol and tries to learn the query from what it sees. Documents are public.

| Hidden from the server | Visible to the server |
|---|---|
| Query text and embedding | Rotation keys and ciphertexts |
| Similarity scores | Timing, sizes and frequency of queries |
| The top-$K$ ranking | Method and dimension in use |

## 4. Methodology

Let $M$ be the number of documents, $d$ the dimension, $p$ the next power of two $\ge d$ (vectors are zero-padded, which leaves dot products unchanged), and $B = S/p$. With $S = 4096$ and $d = 256$, $B = 16$.

### 4.1 Block packing

The query is repeated $B$ times in one ciphertext, and each plaintext holds $B$ documents side by side:

```
query      q0 q1 q2 q3 | q0 q1 q2 q3 | q0 q1 q2 q3 | q0 q1 q2 q3
documents  a0 a1 a2 a3 | b0 b1 b2 b3 | c0 c1 c2 c3 | d0 d1 d2 d3
```

```
for each batch of B documents:
    acc = query_ct * batch_plaintext
    rescale(acc)
    for shift in 1, 2, 4, ..., p/2:
        acc = acc + rotate(acc, shift)
    drop one modulus prime from acc; send it
client: decrypt, read slots 0, p, 2p, ...
```

**Correctness.** Let $v$ be the slots after multiplication and $u_t$ the slots after $t$ rounds of rotate-and-add. We claim $u_t[j] = \sum_{i=0}^{2^t-1} v[j+i]$, with indices mod $S$. For $t=0$ this is immediate. If it holds for $t$, then

$$u_{t+1}[j] = u_t[j] + u_t[j+2^t] = \sum_{i=0}^{2^t-1} v[j+i] + \sum_{i=2^t}^{2^{t+1}-1} v[j+i],$$

which is the claim for $t+1$. After $\log_2 p$ rounds, slot $bp$ holds $\sum_{i<p} v[bp+i]$, which is document $b$'s score. Other slots straddle two documents and are ignored. The argument covers exact arithmetic; Section 6.1 measures the CKKS error.

**Naive baseline.** The baseline is the same code with one document per ciphertext, so packing is the only difference.

### 4.2 The diagonal method

Block packing rotates every *result*, so rotations grow with $M$. Halevi and Shoup's method [2] rotates the *query*, which all documents share. Give document $j$ slot $j$, and let diagonal $k$ hold $D[j, (j+k) \bmod p]$. Repeating the query with period $p$, its rotation by $k$ has $q[(j+k) \bmod p]$ in slot $j$, so

$$\sum_{k=0}^{p-1} \mathrm{diag}_k[j] \cdot \mathrm{rot}_k(q)[j] = \sum_{k=0}^{p-1} D[j,(j+k) \bmod p]\; q[(j+k) \bmod p] = \langle D_j, q\rangle.$$


Every slot is then a valid score. To avoid $p-1$ rotations, write $k = g n_1 + h$ with $n_1 n_2 = p$ and factor out the large step:

$$\sum_{g<n_2} \mathrm{rot}_{g n_1}\Big( \sum_{h<n_1} \mathrm{rot}_{-g n_1}(\mathrm{diag}_{g n_1 + h}) \cdot \mathrm{rot}_h(q) \Big).$$


The inner rotations of public diagonals are free, since they happen before encoding. The $n_1 - 1$ baby-step rotations of $q$ are shared by all documents. Evaluating the outer sum by Horner's rule means only two rotation keys are needed, for steps $1$ and $n_1$.

### 4.3 Predicted cost

| | Naive | Packed | Diagonal |
|---|---|---|---|
| Multiplications | $M$ | $\lceil M/B\rceil$ | $p\,\lceil M/S\rceil$ |
| Rotations | $M\log_2 p$ | $\lceil M/B\rceil\log_2 p$ | $(n_1-1) + (n_2-1)\lceil M/S\rceil$ |
| Result ciphertexts | $M$ | $\lceil M/B\rceil$ | $\lceil M/S\rceil$ |
| Rotation keys | $\log_2 p$ | $\log_2 p$ | 2 |
| *$M{=}1000$, $d{=}256$: mult. / rot.* | 1000 / 8000 | 63 / 504 | 256 / 30 |

The test suite checks these against live operation counters. The diagonal method pays its full cost even for one document, so block packing should win on very small collections.

### 4.4 Reducing communication

Two standard techniques apply to all methods. The query is encrypted symmetrically, so its random half can be sent as a seed, halving the upload. Before replying, the server drops one prime, halving the download.

## 5. Experimental setup

**Parameters.** $N = 8192$, modulus primes of 60, 40, 40 and 60 bits, and $\Delta = 2^{40}$. The 200-bit modulus is under the 218-bit limit for 128-bit classical security in the Homomorphic Encryption Standard [7], and SEAL refuses to run if the limit is exceeded.

**Software and hardware.** SEAL [8] through TenSEAL 0.3.18 [9], Python 3.11, and a MacBook Pro with an Apple M6 and 16 GB of RAM. SEAL runs single-threaded.

**Data.** FiQA [10], a financial question-answering set distributed with BEIR [11]. We use all 648 test queries and 5,000 of the 57,638 documents: every usable document judged relevant to a test query (1,705) plus 3,295 random distractors. Fewer distractors make retrieval easier, so **these scores are not comparable to published FiQA results**; they only compare dimensions with one another. Cost experiments use random unit vectors, since the number of operations does not depend on their content.

**Timing.** Methods run interleaved in random order, after a discarded warm-up, so that drift affects all of them alike. We report medians. Encoding documents happens once per collection and is excluded from query time.

**Noise.** In the scalability experiment, every method slowed down for about four minutes, apparently because another program was using the CPU. This happened to overstate packing's speedup (19.7 times where operation counts predict 16). We decided in advance that a second run would replace the first only if its timings were steadier across database sizes. They were not, so the first run stands and we report speedups from both. The other experiments were steady; in the packing comparison, interquartile ranges were within 2% of the median for naive and packed search.

## 6. Results

### 6.1 Correctness (RQ1)

Over 32,400 scores on synthetic data (three methods, six dimensions, two collection sizes, three seeds), the largest error was $3.6\times10^{-6}$. In 500 encrypted searches on FiQA (50 queries, five dimensions, two methods), it was $2.4\times10^{-6}$, and the top ten documents matched plaintext search **every time**. At these parameters, encryption does not affect search quality.

![Figure 2](../results/figures/fig8_error.png)

*Figure 2. Absolute error of decrypted scores.*

One pattern in the errors was unexpected. Naive search has the *largest* errors, although its computation is the simplest, and within a run nearly all its scores are off by the same amount. The cause is that naive search reads only slot 0, and slot 0 is systematically less accurate. Follow-up tests showed that the offset depends on the rotation keys, not on the query: with one key set, four different queries gave offsets between $2.2$ and $2.5\times10^{-7}$, while another set gave $2.4\times10^{-6}$. This is consistent with key switching, where a coefficient-wise bias is amplified most at the slots evaluated nearest $X=1$, though we did not prove it. Since the offset is shared by all naive scores, it cannot change a ranking.

### 6.2 Packing (RQ2)

| Documents | Plaintext (ms) | Naive (ms) | Packed (ms) | Diagonal (ms) | Packed speedup (run 1 / 2) | Operation ratio | Diagonal speedup (run 1 / 2) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 0.0006 | 75.3 | 4.2 | 40.2 | 17.8× / 19.7× | 16.0× | 1.9× / 2.2× |
| 50 | 0.0008 | 223 | 17.2 | 39.9 | 12.9× / 12.2× | 12.5× | 5.6× / 5.1× |
| 100 | 0.0010 | 437 | 30.1 | 40.0 | 14.5× / 14.3× | 14.3× | 10.9× / 10.8× |
| 500 | 0.0028 | 2,786 | 154 | 47.8 | 18.1× / 15.1× | 15.6× | 58.3× / 49.9× |
| 1,000 | 0.0046 | 4,857 | 309 | 45.6 | 15.7× / 16.3× | 15.9× | 107× / 106× |
| 5,000 | 0.0181 | 26,792 | 1,360 | 66.2 | 19.7× / 15.3× | 16.0× | 405× / 266× |
| 10,000 | 0.1219 | 43,065 | 2,675 | 106 | 16.1× / 16.9× | 16.0× | 407× / 423× |

*Server time per query at $d=256$. Times are from run 1. Speedups are over naive; the operation ratio is the *predicted* packed speedup.*

![Figure 3](../results/figures/fig2_scalability.png)

*Figure 3. Server time by database size.*

Block packing performs as predicted. Its speedup tracks the ratio of operation counts, because both methods run the same operations on each ciphertext and packing simply needs fewer ciphertexts. The match is rough above, where timings are noisy, and close in the steadier comparison across dimensions at 1,000 documents:

| $d$ | Docs per ciphertext | Naive (ms) | Packed (ms) | Diagonal (ms) | Packed speedup | Diagonal speedup |
|--:|--:|--:|--:|--:|--:|--:|
| 768 | 4 | 5313 | 1321 | 131 | 4.0× | 41× |
| 512 | 8 | 4785 | 592 | 70 | 8.1× | 68× |
| 256 | 16 | 4317 | 270 | 40 | 16.0× | 108× |
| 128 | 32 | 3766 | 120 | 26 | 31.5× | 142× |
| 64 | 64 | 3256 | 52 | 16 | 63.2× | 210× |

The diagonal method is nearly flat up to 4,096 documents, where one result ciphertext is enough, and grows slowly after that. It loses to block packing on small collections: at 100 documents packing is faster, at 500 it is not.

**Bandwidth** separates the methods as much as time does. For 1,000 documents, naive search returns 131 MB of ciphertext, packed 8.3 MB and diagonal 131 KB. Every query uploads about 163 KB. Rotation keys, sent once, are 5.6 MB for naive and packed and 1.4 MB for diagonal. For 5,000 documents at 256 dimensions, packed search returns 41 MB, which would take over three seconds on a 100 Mbit/s link (a calculation, not a measurement), longer than computing it. The diagonal method's 262 KB would take about 20 ms.

### 6.3 Dimension (RQ3)

| $d$ | nDCG@10 | Change from 768 (95% CI) | Recall@10 | Packed (ms) | Diagonal (ms) |
|--:|--:|--:|--:|--:|--:|
| 768 | 0.588 | – | 0.659 | 6570 | 220 |
| 512 | 0.580 | −0.008 (−0.015, −0.001) | 0.644 | 2966 | 114 |
| 256 | 0.559 | −0.029 (−0.039, −0.019) | 0.628 | 1322 | 65 |
| 128 | 0.525 | −0.063 (−0.077, −0.049) | 0.600 | 586 | 38 |
| 64 | 0.446 | −0.142 (−0.161, −0.124) | 0.521 | 254 | 23 |

*Quality over 648 queries (plaintext) and server time for 5,000 FiQA documents. Intervals are paired bootstraps over queries.*

![Figure 4](../results/figures/fig6_tradeoff.png)

*Figure 4. Quality against server time. All five diagonal points are Pareto-efficient; every packed point is dominated by the diagonal point at the same dimension.*

Quality falls slowly at first and then quickly. Dropping to 256 dimensions costs 5% of nDCG; dropping to 64 costs 24%. Time falls faster than dimension would suggest from 768 to 512, because 768 is padded to 1,024: truncating to 512 halves the work for 1.4% of nDCG. For this dataset **256 is a reasonable default** and 512 a conservative one.

### 6.4 Where the time goes

| Operation | Median of 500 (µs) |
|---|--:|
| Rotation, three primes | 778 |
| Rotation, two primes | 459 |
| Rescale | 188 |
| Plaintext multiplication | 44 |
| Addition, two primes | 12 |
| Query encryption (client) | 822 |
| Decryption and decoding (client) | 154 |

![Figure 5](../results/figures/fig7_breakdown.png)

*Figure 5. Share of online query time by operation, for 1,000 documents at $d=256$.*

Rotation takes 87% of naive and packed query time, which explains why packing (fewer rotations) and the diagonal method (shared rotations) work. Under the diagonal method rotation falls to about half and multiplication becomes significant, so further savings would have to come from both.

### 6.5 Combined effect (RQ4)

Packing and truncation reinforce each other. Going from 768 to 256 dimensions at 1,000 documents speeds up naive search by only 1.2 times, since it merely skips two of ten rotation rounds. Packed search gains 4.9 times: it skips the same rounds *and* fits four times as many documents per ciphertext. Combining both takes a query from 5,313 ms (naive, 768) to 270 ms (packed, 256), or to 40 ms with diagonals. That is 20 and 133 times faster, for 5% of nDCG.

With a real server process, local query embedding and serialization included, 5,000 FiQA documents take:

| $d$ | Packed (ms) | Diagonal (ms) |
|--:|--:|--:|
| 768 | 7665 | 213 |
| 256 | 1547 | 83 |
| 128 | 706 | 52 |

*Median end-to-end time over 15 queries, over loopback, so without network delay.*

### 6.6 Parameter choice

Every comparison so far uses the same parameters, sized for packing. That isolates the effect of packing, but is it fair to naive search, which needs few slots? We tested other choices at 1,000 documents and $d=256$, all within the 128-bit limit:

| $N$ | Prime bits | Naive (ms) | Packed (ms) | Diagonal (ms) | Largest error |
|--:|---|--:|--:|--:|--:|
| 8192 | 60, 40, 40, 60 (default) | 4261 | 267 | 42 | $1\times10^{-6}$ |
| 8192 | 60, 40, 60 | 2172 | 137 | 25 | $2\times10^{-6}$ |
| 8192 | 50, 30, 50 | 2165 | 135 | 24 | $1\times10^{-3}$ |
| 4096 | 40, 28, 40 | 1034 | 130 | 12 | $4\times10^{-3}$ |
| 16384 | 60, 40, 40, 60 | 9036 | 287 | 88 | $5\times10^{-6}$ |

Two lessons follow. First, **our default is not optimal.** Our circuit multiplies only once, so the second 40-bit prime is never needed, and removing it nearly halves the time without hurting accuracy. Second, **naive search was handicapped.** With its own best parameters it is four times faster. Against that stronger baseline, the packed advantage at 1,000 documents falls from 16 times to 8 (1,034 ms against its own best of 130 ms), and the diagonal advantage from 102 times to 86. The fast $N=4096$ setting has a cost: its errors of up to 0.004 could reorder close scores. Our single test query was unaffected, which is too little evidence to rely on.

## 7. Discussion

**What mattered most.** The largest gain came from changing *what* is rotated. Packing lowers the cost of a rotation per document; the diagonal method makes most rotations independent of the number of documents. Both need to be weighed against bandwidth, where the diagonal method's advantage is larger still.

**Cost of privacy.** At 10,000 documents the diagonal method takes 106 ms, against 0.12 ms for plaintext NumPy: about 870 times slower, and the gap is wider on smaller collections. That is fast enough for interactive use on thousands of documents. Cost is linear in collection size, so the same design would be impractical for millions.

**Is FHE the right tool?** Scores are linear in the encrypted query, so linearly homomorphic encryption would suffice, as Tiptoe shows. CKKS offers real-number arithmetic, small messages, no precomputed hint to download, and room to add encrypted-by-encrypted multiplication later (for private documents, say). For this exact workload at scale, we expect a Tiptoe-style design to be faster.

## 8. Security analysis and limitations

CipherSearch provides query-private semantic vector search under an honest-but-curious server model. Beyond Ring-LWE it assumes *circular security*, because rotation keys encrypt functions of the secret key under that same key. It has not been audited.

**Decrypted scores must stay with the client.** Decrypted CKKS values contain the encryption error. Li and Micciancio [12] show that a passive adversary who sees a ciphertext and its decryption can recover the secret key. Our client never sends scores back. A feature that did, such as usage analytics, would threaten the key itself unless noise were added first [13].

**What is not protected:**

- *Integrity.* A dishonest server can return wrong scores undetected. Privacy and integrity are separate properties; integrity would require verifiable computation. *(v2: partly addressed, with stated limits, in [verification_extension.md](verification_extension.md): records are authenticated against a pinned Merkle root, and scores are audited probabilistically above the CKKS noise floor.)*
- *Active attacks.* CKKS is not secure against chosen ciphertexts. A malicious server could send crafted results and watch how the client reacts.
- *Later actions.* Downloading the top document from the same server reveals the result.
- *Metadata.* Timing, sizes and query frequency are visible.
- *The prototype itself.* Both processes run on one machine, so a compromised operating system defeats the separation.

**Limits of the evaluation.** We used one dataset, one model, one laptop and a loopback network. The FiQA subset makes retrieval easier than the full corpus. Encoded documents are large, about 50 MB of memory per 4,096 documents at $d=256$. We chose SEAL because it installs as a prebuilt package on macOS and did not compare libraries.

## 9. Future work

- **Integrity:** prove that the server evaluated the circuit correctly. *(v2 takes a first, partial step; see [verification_extension.md](verification_extension.md).)*
- **Private document retrieval:** fetch the chosen document without revealing which one.
- **Linear schemes:** compare with a Tiptoe-style design on the same data.
- **Sublinear search:** cluster the documents. Naively this leaks the query's topic, because the client names a cluster.

## 10. Conclusion

Encrypted semantic search over thousands of documents is practical on a laptop if the computation is arranged around its most expensive operation, rotation. Block packing delivers the speedup its operation count predicts, the diagonal method does much better by sharing rotations across documents, and Matryoshka truncation multiplies both gains for a small loss in quality. Encryption changed no rankings in our tests. What remains expensive is scale, and what remains unaddressed is whether the server's answer is correct.

## AI assistance

The code, experiments and a draft of this report were produced with Claude Code (Anthropic). This includes the v2 integrity extension: the Merkle commitment, the randomized audit and its analysis, the tampering and overhead experiments, the gnark circuit, and the drafts of verification_extension.md and soundness_analysis.md. *[Victor: revise this statement to match the course policy and to describe your own contribution — which design decisions, checks and text are yours.]*

## References

1. J. H. Cheon, A. Kim, M. Kim, Y. Song. Homomorphic Encryption for Arithmetic of Approximate Numbers. ASIACRYPT 2017. [ePrint 2016/421](https://eprint.iacr.org/2016/421)
2. S. Halevi, V. Shoup. Algorithms in HElib. CRYPTO 2014. [ePrint 2014/106](https://eprint.iacr.org/2014/106)
3. A. Kusupati et al. Matryoshka Representation Learning. 2022. [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
4. A. Henzinger, E. Dauterman, H. Corrigan-Gibbs, N. Zeldovich. Private Web Search with Tiptoe. SOSP 2023. [ePrint 2023/1438](https://eprint.iacr.org/2023/1438)
5. V. Lyubashevsky, C. Peikert, O. Regev. On Ideal Lattices and Learning with Errors over Rings. EUROCRYPT 2010. [ePrint 2012/230](https://eprint.iacr.org/2012/230)
6. Z. Nussbaum, J. X. Morris, B. Duderstadt, A. Mulyar. Nomic Embed: Training a Reproducible Long Context Text Embedder. 2024. [arXiv:2402.01613](https://arxiv.org/abs/2402.01613)
7. M. Albrecht et al. Homomorphic Encryption Standard. 2019. [ePrint 2019/939](https://eprint.iacr.org/2019/939)
8. Microsoft SEAL. <https://github.com/microsoft/SEAL>
9. A. Benaissa, B. Retiat, B. Cebere, A. E. Belfedhal. TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic Encryption. 2021. [arXiv:2104.03152](https://arxiv.org/abs/2104.03152)
10. M. Maia et al. WWW'18 Open Challenge: Financial Opinion Mining and Question Answering. WWW Companion 2018. [doi:10.1145/3184558.3192301](https://doi.org/10.1145/3184558.3192301)
11. N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models. 2021. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
12. B. Li, D. Micciancio. On the Security of Homomorphic Encryption on Approximate Numbers. EUROCRYPT 2021. [ePrint 2020/1533](https://eprint.iacr.org/2020/1533)
13. B. Li, D. Micciancio, M. Schultz, J. Sorrell. Securing Approximate Homomorphic Encryption Using Differential Privacy. CRYPTO 2022. [ePrint 2022/816](https://eprint.iacr.org/2022/816)
