# CipherSearch

**Search someone else's documents without telling them what you are looking for.**

CipherSearch is a semantic search engine in which the server never learns the query. The client encrypts a query embedding with CKKS homomorphic encryption; the server computes similarity scores directly on the ciphertext and returns encrypted scores that only the client can read.

CPSC 4410 final project (Yale), *Verifiable, Private, Decentralized Computing in the Age of AI.*

**Version 2** adds integrity checks: privacy-preserving retrieval with authenticated database membership and private probabilistic auditing of computation results. See [Integrity extension (v2)](#integrity-extension-v2).

## Why

A bank that searches "semiconductor acquisition targets" reveals its strategy to whoever runs the search engine, even if every document is public. HTTPS does not help, because the server must decrypt the query to answer it. CipherSearch removes that step.

The obstacle is cost, so the research question is: **how cheap can encrypted search get without hurting search quality?** Three ideas are implemented and measured:

1. **Block packing (SIMD).** Score many documents with one ciphertext operation.
2. **Matryoshka embeddings.** Use shorter vectors, at a measured cost in quality.
3. **Diagonal packing.** Rotate the query once rather than rotating every result (Halevi and Shoup's matrix-vector method).

## Results

Measured on a MacBook Pro (Apple M6), single-threaded, with 128-bit CKKS parameters.

**Speed** (server time per query, 256 dimensions):

| Documents | Naive | Block packing | Diagonal packing |
|--:|--:|--:|--:|
| 100 | 437 ms | 30 ms | 40 ms |
| 1,000 | 4.9 s | 309 ms | 46 ms |
| 10,000 | 43 s | 2.7 s | 106 ms |

Timings vary by 10–30% with whatever else the laptop is doing. Naive search tuned with its own parameters is about four times faster than shown ([report](report/draft.md), section 6.6).

![Server time by database size](results/figures/fig2_scalability.png)

**Accuracy.** In 500 encrypted searches over real data, the top ten documents matched unencrypted search every time.

**Shorter embeddings** (5,000 FiQA documents, 648 queries):

| Dimension | nDCG@10 | Block packing | Diagonal packing |
|--:|--:|--:|--:|
| 768 | 0.588 | 6.6 s | 220 ms |
| 256 | 0.559 | 1.3 s | 65 ms |
| 64 | 0.446 | 0.25 s | 23 ms |

![Quality against latency](results/figures/fig6_tradeoff.png)

## Architecture

![Architecture](results/figures/fig1_architecture.png)

Client and server are separate processes. The server receives rotation keys and ciphertexts, never the secret key.

**Threat model in brief.** For privacy the server is honest but curious, and the documents are public. CipherSearch hides the query, its embedding and the scores. It does **not** prove the server computed correctly, hide timing or message sizes, or protect a compromised client. v2 adds *probabilistic detection* of wrong scores and authentication of fetched records, against a server that may cheat, under the conditions below. Details: [SECURITY.md](SECURITY.md).

## Quick start (no dataset or model download)

Requires Python 3.11 to 3.14. Tested on macOS arm64 with Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/smoke_test.py            # does CKKS work on this machine?
python -m pytest                        # about 10 seconds
python scripts/run_demo.py --synthetic --compare
```

`requirements.txt` pins the exact versions behind the reported results.

## Search real financial documents

```bash
pip install -e ".[dev,embed]"
python scripts/prepare_dataset.py       # FiQA: 5,000 documents, 648 queries
python scripts/prepare_embeddings.py    # 550 MB model download, then about 5 minutes

python scripts/run_demo.py "How do rising interest rates affect corporate debt?"
python scripts/run_demo.py --compare "Should I pay off my mortgage early?"
python scripts/run_demo.py              # type queries interactively
```

Options: `--method {plaintext,naive,packed,diagonal}`, `--dim {768,512,256,128,64}`, `-k`, `--docs`. Lines starting with `[server]` are the server's own log and show everything it can see.

## Integrity extension (v2)

Two checks, each with a narrow guarantee. Neither is a proof that the CKKS computation was correct, and neither works without a trusted offline setup step.

1. **Authenticated records (Merkle tree).** The documents are committed in an RFC 6962 Merkle tree over canonical records. The client pins the manifest digest. A record fetched with its membership proof is checked against that pin. This shows the record belongs to the snapshot. It does not show that the ranking is right. Fetching records reveals which ones to the server.
2. **Private randomized audit.** Offline, a trusted party draws secret random vectors r and stores w = rᵀD. Online, the client checks |rᵀy − w·q| ≤ τ on the decrypted scores y. The idea is Freivalds-style, with a tolerance because CKKS is approximate. The server never sees r, w or the outcome, and every challenge is used once.

**Results** (FiQA, 5,000 documents, d = 256; [report](report/verification_extension.md)):

- **Honest results.** No false rejections in 54,000 audits of honest, held-out CKKS results.
- **One score changed by 10⁻³.** Detected in 94% of trials with one challenge and 100% with four (diagonal). For packed: 69% and 99%. Changes of 10⁻⁴ sit at the CKKS noise floor and are often missed. *(Score-level simulation on real CKKS outputs.)*
- **Real ciphertext tampering with public keys only.** add_plain of 10⁻³ or more, dropped or swapped ciphertexts, replays, a wrong database: every trial detected.
- **Cost.** +1.1 ms per query on a 72 ms diagonal search (audit 0.35 ms; fetching and verifying 10 records 0.6–0.8 ms). Per challenge the client stores 2 KB, independent of the database size.
- **Limits, demonstrated.** A server that learns a challenge, or gets accept/reject feedback on a reused one, defeats the audit. The audit is not faster than plain recomputation in most settings; its advantage is that the client does not need the database.
- **Optional SNARK.** gnark/Groth16 proves *one* negacyclic polynomial multiplication with toy parameters (1.35 s for N = 1024). Extrapolating, about 83M constraints would be needed for one product at CKKS size, before counting the hundreds of products in a query. [experiments/polynomial_proof](experiments/polynomial_proof/README.md)

```bash
python scripts/trusted_setup.py                 # trusted, offline: manifest, Merkle tree, 1,000 challenges -> runtime/trusted/
python scripts/run_demo.py --verify --compare "Should I pay off my mortgage early?"
python scripts/run_demo.py --simulate-tampering promote "Is gold a good hedge?"   # also: replay, database, drop, record
python scripts/run_demo.py --synthetic --verify                 # no dataset needed
```

`--verify` creates the trusted state automatically if it is missing. `--simulate-tampering` starts an intentionally malicious server for teaching purposes.

![Detection against corruption size](results/verification/figures/figD_detection.png)

## Version 3: affordable, privacy-preserving agent infrastructure

Branch `affordable-agent-infra`. The question: can retrieval for everyday AI-agent tasks rely less on a trusted provider while staying affordable? Version 3 adds:

- a synthetic, labelled benchmark of email, scheduling, finance, investment-research and memory tasks (`src/ciphersearch/workloads/`);
- an exact BFV PIR prototype that fetches padded, Merkle-authenticated records (`src/ciphersearch/pir/`);
- a deterministic local router that treats privacy as a constraint and minimizes modelled cost (`src/ciphersearch/agent/`);
- an emulated provider that logs what it can observe, and benchmarks comparing four architectures on identical queries (`benchmarks/v3_*.py`).

Headline results on FiQA (M = 5,000, d = 256, loopback, medians):

| | Latency | Provider learns |
|---|---|---|
| A, conventional | 9.67 ms | the task |
| B, local | 9.18 ms | nothing |
| C, CipherSearch | 87.0 ms | which records are fetched |
| D, + PIR | 5,454 ms | that fetches happened |

The router executed 360 tasks (plus a 100-task day with a longer budget for hidden-access tasks). The provider's logs contained none of the sensitive task texts. Most of the privacy came from keeping personal data local. Encrypted retrieval matters for sensitive queries against remote data that cannot be copied. Costs are modelled, not measured. Paper draft: `paper/main.pdf`. Reproduce: `paper/appendix/B_reproducibility.tex`.

## Reproduce the experiments

```bash
python scripts/reproduce_results.py --quick   # a few minutes, synthetic data, results/quick/
python scripts/reproduce_results.py           # everything; keep the laptop plugged in
```

| Experiment | Command (`python benchmarks/…`) | Output |
|---|---|---|
| 1. Correctness | `correctness.py` | Fig. 8 |
| 2. Scalability | `scalability.py` | Figs. 2, 3 |
| 3. Packing efficiency | `packing_efficiency.py` | Figs. 7, 9 |
| 4. Dimension trade-off | `dimension_tradeoff.py` | Figs. 4, 5, 6 |
| 5. Operation profiling | `operation_profiling.py` | table |
| 6. CKKS parameters | `parameter_sensitivity.py` | table |
| 7. End to end | `end_to_end.py` | table |

Each takes `--config configs/full_benchmark.yaml`. Then run `summarize.py` and `generate_figures.py`. Raw data goes to `results/raw/`, with an `.env.json` beside each file recording the hardware, power source and load.

**v2 experiments** write to `results/verification/` and never touch v1 results. Run them in this order, because the calibration feeds the tolerance:

| RQ | Command (`python benchmarks/…`) | Output |
|---|---|---|
| 5 | `merkle_benchmark.py` | Fig. B |
| 6 | `audit_calibration.py`, then `tolerance_analysis.py` (writes `configs/audit.json`) | Fig. E |
| 6 | `tampering_benchmark.py` (score-level simulation), `tampering_ciphertext.py` (real CKKS) | Fig. D |
| 6/7 | `audit_benchmark.py` | Fig. C |
| 7 | `verification_overhead.py` | Fig. F |
| 8 | `python experiments/polynomial_proof/scripts/run_snark_bench.py` (needs Go) | Fig. G |
| — | `verification_figures.py` | Figs. A–G |

## Repository

```
src/ciphersearch/   config, plaintext, packing, ckks_backend (public operations only),
                    naive_search, packed_search, diagonal_search, methods,
                    client (holds the secret key), server, protocol,
                    embeddings, datasets, metrics
  commitments/      v2: canonical records, RFC 6962 Merkle tree, manifest
  verification/     v2: challenge pool, tolerance model, randomized audit (client only)
  security/         v2: authenticated client, trusted setup, malicious server (experiments only)
scripts/            smoke_test, prepare_dataset, prepare_embeddings, run_demo, reproduce_results, trusted_setup
benchmarks/         one file per experiment, plus summarize and generate_figures (v2: verification_figures)
tests/              pytest suite; the encryption tests run real CKKS
report/             draft.md, verification_extension.md, soundness_analysis.md, references.bib
experiments/polynomial_proof/   optional gnark circuit for one negacyclic multiplication
```

Start with [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for an explanation from scratch, or [report/draft.md](report/draft.md) for the research report.

## Limitations

- Integrity is partial. Without `--verify`, a dishonest server could return wrong scores undetected. With it, wrong scores are caught only probabilistically and above the CKKS noise floor, and only if trusted preprocessing was done and the challenges stay secret.
- `--verify` reveals the indices of fetched records to the server.
- Assumes public documents.
- Benchmarks use 5,000 FiQA documents, so retrieval scores are not comparable to published BEIR results.
- One laptop, single-threaded, loopback network.
- A research prototype, not audited.

## References

CKKS ([Cheon et al. 2017](https://eprint.iacr.org/2016/421)) ·
Halevi–Shoup ([2014](https://eprint.iacr.org/2014/106)) ·
CKKS decryption risk ([Li and Micciancio 2021](https://eprint.iacr.org/2020/1533)) ·
Tiptoe ([Henzinger et al. 2023](https://eprint.iacr.org/2023/1438)) ·
Matryoshka ([Kusupati et al. 2022](https://arxiv.org/abs/2205.13147)) ·
[nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) ·
[BEIR](https://github.com/beir-cellar/beir) / [FiQA](https://huggingface.co/datasets/BeIR/fiqa) (CC-BY-SA 4.0) ·
[Microsoft SEAL](https://github.com/microsoft/SEAL) ·
[TenSEAL](https://github.com/OpenMined/TenSEAL).
Full list: [report/references.bib](report/references.bib).
