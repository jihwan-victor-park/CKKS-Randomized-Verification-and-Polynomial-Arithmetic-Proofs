# CipherSearch v3 research plan

**Working title.** CipherSearch: Towards Affordable, Privacy-Preserving AI Agent Infrastructure.
*An Experimental Study of Cryptographic Privacy, Computational Integrity, and Cost in Everyday AI Workflows.*
(The title will be narrowed if the final scope is smaller: the system is a retrieval layer, not an agent.)

Branch: `affordable-agent-infra`, created from `cryptographic-verification` at `347d804`.
Nothing is pushed or merged. v1 and v2 code, results and documents stay in place; v3 results go
under `results/v3/`.

## 1. What was verified before starting (2026-12-11)

| Check | Result |
|---|---|
| Working tree | clean on `cryptographic-verification` (`347d804`) |
| `pytest` | 292 passed in 10.7 s |
| Go SNARK tests | `ok ciphersearch/polyproof` |
| v1 headline numbers | re-read from `results/summaries/`: diagonal 213 ms at d=768, M=5000 (end to end); packed 7,665 ms; nDCG@10 0.588 (768) → 0.559 (256) |
| BFV in `tenseal.sealapi` | BatchEncoder, row rotations, noise budget and mod-switch available; a scratch PIR prototype returned the right record (M = 4,096) in 0.68 s server time |

**What v2 can actually protect.** Under an honest-but-curious retrieval server: the query
embedding (CKKS, RLWE). Under a malicious server: record membership in a pinned snapshot
(Merkle) and, with trusted preprocessing and fresh secret challenges, a conditional bound on
undetected score corruption (randomized audit). It does **not** hide which records are fetched
afterwards, the document embeddings (plaintext on the server), the number of queries, timing, or
anything sent to a language model.

## 2. Central question and hypothesis

Can retrieval infrastructure for AI agents reduce how much users must trust service providers
while staying affordable and useful for everyday tasks?

Hypothesis to test (not assume): using expensive cryptography only where a task's privacy
requirement demands it gives a better privacy–cost balance than one architecture for all tasks.
It would be **refuted** if (a) local processing is feasible and cheaper for nearly every task, or
(b) the encrypted path is too slow or costly even for the tasks that need it.

Four dimensions: privacy (hard constraint), cost/latency, retrieval utility, integrity.

## 3. Smallest experiments that answer the question

| # | Experiment | Answers | Priority |
|---|---|---|---|
| E0 | Re-verify v1/v2 results; reuse, do not rerun, unless needed | baseline facts | 1 |
| E1 | Synthetic workloads (email, calendar, finance, memory) + FiQA, with labels; separate semantic from structured tasks | is the benchmark realistic and checkable | 2 |
| E2 | Local (NumPy/SQLite) vs conventional remote (emulated HTTP server) vs CKKS diagonal, M ∈ {100, 1k, 10k}, d ∈ {64…768} | latency, bytes, quality per architecture | 3 |
| E3 | Exposure audit: instrument each server and record which fields it receives | what each party sees | 3 |
| E4 | Deterministic privacy router + cost-minimizing selection over a feasible set; daily mixes of 10/50/100/500 tasks at several sensitive shares | does hybrid beat single-architecture policies | 4–5 |
| E5 | Cost model from measured CPU time and bytes; cited cloud prices; break-even vs downloading the public database | affordability | 5 |
| E6 | Exact single-server PIR (BFV) for fetching padded, Merkle-authenticated records; compare with ordinary fetch and full download | cost of hiding fetched indices | 7 |
| E7 | Encrypted document embeddings: ct×ct vs ct×pt (single key) | cost of a private remote database | 8 |
| E8 | Optional demo (CLI + static HTML) | communication | 9 |

## 4. Design decisions fixed in advance

* **Privacy is a constraint, not a score.** The router first removes architectures that violate
  the task's policy, then minimizes cost among the rest. Unknown sensitivity → local.
* **The router is local and deterministic.** It never sends the query anywhere to decide. A
  keyword/regex check may raise sensitivity, never lower it. No LLM in the decision.
* **Structured tasks stay structured.** Calendar conflicts, recurring payments and category
  filters use SQLite/deterministic code, evaluated for exact correctness.
* **Emulated servers are labelled as emulators.** No claim about any provider's deployment.
* **PIR uses exact arithmetic (BFV), not CKKS.** Records are padded to one fixed size, so the
  response size does not depend on the record. The payload carries the record, its text and its
  Merkle proof; the client verifies against the pinned manifest.
* **Prices are cited with provider, date and instance;** costs are labelled as modelled.
* **Tolerances and policies are not tuned on evaluation data.** The audit τ from v2 is reused.
* **Same timing policy as v1:** single-threaded SEAL, warm-up discarded, randomized order.

## 5. Threat model summary (detailed in SECURITY.md and the paper)

Parties: trusted local client; remote LLM provider; remote retrieval provider; data provider;
tool/connector provider; network observer. For every architecture the paper tabulates which of
these can observe the raw instruction, query embedding, document text/embeddings, fetched IDs,
scores, retrieved context, identity and timing. Confidentiality claims are honest-but-curious;
integrity claims are the v2 malicious-server experiments. If a cloud LLM receives the
instruction or retrieved context, retrieval cryptography cannot hide them from it.

## 6. Deliverables and where they go

| Deliverable | Location |
|---|---|
| Workload generators and labels | `src/ciphersearch/workloads/`, data regenerated into `data/workloads/` (not committed) |
| Architectures, router, cost model | `src/ciphersearch/agent/` |
| PIR | `src/ciphersearch/pir/` |
| Encrypted-database experiment | `experiments/encrypted_database/` |
| Benchmarks and figures | `benchmarks/v3_*.py`, `results/v3/raw`, `results/v3/figures` |
| Paper | `paper/` (LaTeX; compiled with the installed Tectonic if it works) |
| Docs | README, SECURITY, LEARNING_GUIDE, PROJECT_STATUS updated; this plan |

## 7. Out of scope

A homomorphic LLM; multi-user encrypted databases; real accounts or employer data; paid APIs or
cloud resources; claims about commercial architectures without primary sources.
