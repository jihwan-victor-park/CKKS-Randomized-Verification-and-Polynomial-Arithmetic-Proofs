# CipherSearch: project plan

CPSC 4410 final project (25% of the grade). Option chosen: *build an application using a modern FHE library.*

## Question

How far can the cost of CKKS-encrypted semantic search be cut while keeping retrieval quality and query privacy?

| | Research question | Answered by |
|---|---|---|
| RQ1 | Do encrypted scores and rankings match plaintext search? | `benchmarks/correctness.py`, `scalability.py` |
| RQ2 | How much does SIMD packing save? | `packing_efficiency.py`, `scalability.py`, `operation_profiling.py` |
| RQ3 | Can Matryoshka truncation cut cost without hurting quality? | `dimension_tradeoff.py` |
| RQ4 | What is the combined effect? | `dimension_tradeoff.py`, `end_to_end.py` |

## Architecture decisions

| Decision | Choice | Reason |
|---|---|---|
| CKKS backend | Microsoft SEAL through `tenseal.sealapi` 0.3.18 | Native macOS arm64 wheel; exposes rotation, rescaling and selective Galois keys. OpenFHE was the first preference, but PyPI has Linux wheels only, so macOS needs a C++ source build. That build was not attempted: SEAL already provides every primitive needed, and reviewers can `pip install` it. |
| Python | 3.11 in `.venv` (via uv) | Supported by every dependency |
| Parameters | N=8192, primes [60,40,40,60], scale 2^40 | 200 bits against a 218-bit limit at 128-bit security |
| Query encryption | Symmetric, seed-compressed | The client owns the key anyway; halves the upload and needs no public key |
| Result ciphertexts | Switched down to one prime before sending | Halves the download at almost no cost; applied to every method |
| Baseline | Naive = packed code with one document per batch | The only difference between the two is packing |
| Embeddings | nomic-embed-text-v1.5 through ONNX Runtime | No `trust_remote_code`, no PyTorch, runs locally |
| Data | FiQA: all 648 test queries, 5,000 documents | All relevant documents plus seeded distractors |
| Client/server | Two processes, HTTP on loopback | The server process never holds a key; enforced by tests |

## Milestones

Required: (1) environment and smoke test, (2) plaintext and naive CKKS, (3) SIMD packing,
(4) client/server separation, (5) real embeddings, (6) benchmarks, (7) documentation and demo.

Optional, in scope: diagonal (Halevi–Shoup) packing, CKKS parameter sensitivity.
Optional, left as future work: IVF clustering, Streamlit interface, SEC filings corpus.

## Risks

| Risk | Mitigation |
|---|---|
| Timing drift on a laptop | Interleaved random order, warm-up, medians with IQR, AC power, `caffeinate` |
| Misread packed slots | Slot arithmetic tested without encryption; mutation-tested suite |
| Subset makes retrieval look easy | Reported as a subset; dimensions are only compared with each other |
| Overclaiming privacy | `SECURITY.md` lists what is *not* protected |

## Acceptance criteria

- A real encrypted dot product decrypts to about 70, and rotation direction is verified.
- Encrypted scores match NumPy within 1e-4 for every method, shape and dimension tested.
- Packed search uses fewer counted operations than naive search in the same context.
- A server process that never receives the secret key answers queries.
- Every reported number traces to a file in `results/raw/` and a command.

`PROJECT_STATUS.md` tracks progress against this plan.
