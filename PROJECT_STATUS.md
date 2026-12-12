# Project status

Last updated: 2026-12-11 (v3). Nothing is marked done unless it was run.

## Milestones

| # | Milestone | Status | Evidence |
|---|---|---|---|
| 1 | Environment and smoke test | Done | `scripts/smoke_test.py` passes; [1,2,3,4]·[5,6,7,8] decrypts to 70.0000007 |
| 2 | Plaintext and naive CKKS | Done | `tests/test_plaintext.py`, `tests/test_encrypted_search.py` |
| 3 | SIMD packing | Done | Live operation counts equal predictions; measured speedup matches |
| 4 | Client/server separation | Done | `tests/test_client_server.py`; separate processes |
| 5 | Real embeddings | Done | 5,000 FiQA documents, 648 queries; real questions return the same top results with and without encryption |
| 6 | Benchmarks | Done | `results/raw/`, `results/summaries/`, nine figures |
| 7 | Documentation and demo | Done | README, LEARNING_GUIDE, SECURITY, `report/draft.md`, `scripts/run_demo.py` |
| 8 | Optional | Partly | Done: diagonal packing, CKKS parameter study. Not done: IVF, Streamlit, SEC filings |

## v2: integrity extension (branch `cryptographic-verification`)

Plan: [CRYPTOGRAPHY_EXTENSION_PLAN.md](CRYPTOGRAPHY_EXTENSION_PLAN.md). Report: [report/verification_extension.md](report/verification_extension.md).

| # | Milestone | Status | Evidence |
|---|---|---|---|
| 1 | Repository inspection | Done | 109 tests passed on the new branch; headline v1 numbers re-checked against `results/summaries/` |
| 2 | Merkle commitments (RQ5) | Done | `commitments/`; `tests/test_merkle.py`, `tests/test_manifest.py`; `results/verification/raw/merkle.csv` |
| 3 | Randomized audit (RQ6) | Done | `verification/`; `report/soundness_analysis.md`; 0 false rejections in 54,000 honest checks (`honest_audit.csv`) |
| 4 | Security experiments | Done | Score-level (`tampering_score_level.csv`, labelled simulation), ciphertext-level (`tampering_ciphertext_level.csv`, real CKKS), known and reused challenge attacks |
| 5 | Integration and demo | Done | `run_demo.py --verify`, `--simulate-tampering`; `tests/test_authenticated_search.py` (separate server processes, honest and malicious) |
| 6 | Documentation | Done | This file, README, SECURITY, LEARNING_GUIDE §15–17, report, figures A–G |
| 7 | Optional SNARK (RQ8) | Done, toy scope | `experiments/polynomial_proof/`: gnark circuit, 9 Go tests, 29 Python tests, `results/snark_bench.csv` (24 configurations, all proofs verified) |

## v3: affordable, privacy-preserving agent infrastructure (branch `affordable-agent-infra`)

Plan: [V3_RESEARCH_PLAN.md](V3_RESEARCH_PLAN.md). Paper draft: [paper/main.pdf](paper/main.pdf) (sources in `paper/`; every number comes from `paper/make_numbers.py`).

| # | Milestone | Status | Evidence |
|---|---|---|---|
| E0 | Preserve and verify | Done | Branch created from `cryptographic-verification` at `347d804` with a clean tree; 292 tests passed first; v2 numbers recomputed from raw CSVs |
| E1 | Synthetic workloads | Done | `src/ciphersearch/workloads/`, `scripts/make_workloads.py` (10,000 emails / 982 queries, 2,000 notes / 88 queries, 75 events, 649 transactions; hashes in `data/workloads/manifest.json`) |
| E2–E3 | A/B/C/D on identical queries | Done | `results/v3/raw/architectures_combined.csv` (FiQA from the steadier rerun, see `other_runs/README.md`) |
| E4 | Router on daily mixes | Done | `daily_decisions.csv`, `daily_privacy_audit.json` (0 sensitive texts seen in 360 + 100 executed tasks), `daily_policies.csv` (modelled) |
| E5 | Cost model and break-even | Done (modelled) | `src/ciphersearch/agent/costs.py`, `paper/tables/policies.tex`, `breakeven.tex` |
| E6 | BFV PIR | Done | `src/ciphersearch/pir/`, `tests/test_pir.py`, `pir_scaling.csv` (every fetch exact, noise budget ≥ 10 bits) |
| E7 | Encrypted document embeddings | Done | `experiments/encrypted_database/ct_ct_search.py`, `encrypted_database.csv` |
| E8 | Paper and figures | Draft | `paper/main.pdf` (20 pages incl. references and appendix), figures 1–10 |
| P9 | UI / MCP demo | Not done | Out of time; not attempted |

### Tests (v3)

`pytest`: **326 passed** (2026-12-11), including `tests/test_pir.py` (11), `tests/test_router.py` (18 with parametrized cases) and `tests/test_workloads.py` (5). Go tests unchanged.

### Known issues (v3)

- **Machine conditions.** Every v3 measurement ran on battery, with other applications open and swap nearly full. The first FiQA run was visibly disturbed and was replaced by a steadier rerun under a rule fixed in advance. Both runs are kept.
- **Provider RSS is unreliable** under macOS memory compression. PIR memory is reported as computed plaintext bytes.
- **PIR with 12,288-byte records was not run at M = 10,000** (upper bound 3.2 GB of precomputed plaintexts: 3 chunks × 4,096 diagonals × 262 KB).
- **Two audit bugs were found and fixed.** (1) The exposure and leak audits matched text inside `json.dumps`, which escapes typographic quotes. 36 of 648 FiQA questions were affected, and the audit reported 58/64 instead of 64/64 for A. (2) The daily generator could draw the same question as a public and a confidential task, which caused one false "leak". Both audits were re-executed. See `results/v3/raw/other_runs/README.md`.
- **Hide-access tasks are held at the pre-set 5 s budget.** D's FiQA latency is 5.45 s. A separately labelled day with a 10 s budget exercises D.
- **Dollar figures are modelled.** An M6 core is charged as one vCPU, and client power (15 W) is assumed.
- **The v2 `--verify` index leak** is what D addresses, at the measured cost.
- **The paper is longer than the 10–12 pages suggested**: about 15 pages of body text. Candidates to cut: §2 detail, §9, §10.

### Remaining, for Victor (v3)

- [ ] Rewrite §1.1 (motivation) in your own words. It is a draft based only on what you told me.
- [ ] Complete the AI-assistance disclosure (`paper/sections/13_ai_disclosure.tex`); the bracketed part must be yours.
- [ ] Read the paper against `paper/tables/numbers.tex` and the CSVs; decide what to cut.
- [ ] Work through `LEARNING_GUIDE.md` Part III and its oral-defense questions.
- [ ] Everything is committed locally on `affordable-agent-infra`; nothing has been pushed or submitted.

## Tests

`pytest`: **292 passed** in 7.7 s, four consecutive runs (2026-12-11, v2; includes `experiments/polynomial_proof/tests`). Go: `cd experiments/polynomial_proof/circuits && GOPROXY=off go test ./...`, 9 tests passed.

v1 (2026-12-11): 109 passed in 5.4 s. The README quick start was also run in a clean environment with `pip`: smoke test passed, 109 tests passed, demo worked. The clean-environment check was **not** repeated for v2.

Earlier, six bugs were planted on purpose (wrong slot, wrong rotation, leaked query and so on). The test suite caught all six, and the code was restored.

## Commands

```bash
.venv/bin/python scripts/trusted_setup.py                     # v2 trusted state -> runtime/trusted/
.venv/bin/python scripts/run_demo.py --verify --compare "Should I pay off my mortgage early?"
.venv/bin/python scripts/smoke_test.py
.venv/bin/python -m pytest
.venv/bin/python scripts/run_demo.py --synthetic --compare
.venv/bin/python scripts/run_demo.py --compare "Should I pay off my mortgage early?"
.venv/bin/python scripts/reproduce_results.py            # full benchmarks, about 35 minutes
.venv/bin/python benchmarks/summarize.py && .venv/bin/python benchmarks/generate_figures.py
```

Dependencies: pinned in `requirements.txt` (Python 3.11.17, TenSEAL 0.3.18, NumPy 2.4.6).

## Design decisions

The main ones are in [PROJECT_PLAN.md](PROJECT_PLAN.md). Made since:

- **The report is one file.** The brief suggested separate `outline.md` and `methodology.md`; both are sections of `report/draft.md`, which avoids keeping copies in sync.
- **Two benchmarks were run twice**, because something, apparently another program, slowed the first attempt. Rule set in advance: the rerun counts only if it is steadier. Scalability was not, so the first run stands and the report shows both. Operation profiling was, so the rerun is used. Everything is kept in `results/raw/other_runs/`.

## Known issues and limits

v2:

- **Calibration was violated once.** Packed search under evaluation key set 3 had per-score RMS error 1.24·10⁻⁶, which is 3.7 times the calibration maximum. No false rejection followed (largest |ρ|/τ was 0.61), but the completeness bound did not formally apply to those 20 queries. The cause is unknown.
- **The seeded audit is slower than recomputing Dq** in most measured settings. It wins with k = 4 only at M = 10,000, d = 768. Its benefit is client storage (2 KB per challenge), not speed.
- **Corruptions below about 10⁻⁴ are not detected.** This is the CKKS noise floor. The smallest change that lifts a document into the top 10 is detected only 77% of the time for packed search (k = 4).
- **A flaky unit test was found and fixed.** `test_modified_database_is_caught[perturb-all]` failed one full-suite run. Its corruption was near τ, and it was accepted 501 times in 3,000 trials. The test now uses a 30× larger perturbation (0 acceptances in 3,000). The small-perturbation rate is reported as a measurement instead. Earlier "263 passed" runs were therefore partly luck.
- **No signatures and no TLS.** The manifest digest must reach the client by some trusted channel.
- **`--verify` leaks which records are fetched.**
- **The end-to-end overhead run was on battery power with load average about 4.** Differences below a few percent are noise; packed "+audit" came out faster than the original.
- **The SNARK covers one toy ring multiplication** with a single-party development setup. N = 8192 was not run; its cost is an extrapolation.
- **One ciphertext-level replay run was archived.** A duplicated query made one "replay" honest. It is kept in `results/verification/raw/other_runs/` and was rerun with queries drawn without replacement.

v1:

- The default parameters `[60,40,40,60]` carry a prime this workload never uses. `[60,40,60]` is nearly twice as fast at the same security level. The default was kept because every experiment uses it, and the report says so.
- Naive search with its own best parameters (N=4096) is four times faster than the naive baseline in the main tables. The report gives both comparisons.
- The N=4096 setting was checked with one query only, so its effect on rankings is not established.
- FiQA is a 5,000-document subset, so scores are not comparable to published ones. Relevance labels pointing to empty documents were dropped.
- OpenFHE was not tried: there is no macOS wheel, and SEAL has every operation needed.
- The M2 Air in the brief is not the machine used. All numbers are from a MacBook Pro with an M6.
- No PDF of the report yet: pandoc is not installed on this machine.
- The follow-up tests behind the slot-0 observation (report, section 6.1) are in `benchmarks/slot_error.py`.

## Remaining, for Victor

- [ ] Check the course policy on AI assistance, then rewrite that section of the report.
- [ ] Revise `report/draft.md` in your own words.
- [ ] Work through `LEARNING_GUIDE.md`, section 14 especially.
- [ ] Read `report/verification_extension.md` and `report/soundness_analysis.md`; check each claim against the CSVs before submitting.
- [ ] Work through `LEARNING_GUIDE.md` sections 15–17, the v2 oral-defense questions in particular.
- [ ] Rewrite the AI-assistance statement to cover v2.
- [ ] The v2 work is committed locally on `cryptographic-verification`; nothing has been pushed. Publishing and merging are your decision.
