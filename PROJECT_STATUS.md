# Project status

Last updated: 2026-12-11. Nothing is marked done unless it was run.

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

## Tests

`pytest`: **109 passed** in 5.4 s (2026-12-11). The README quick start was also run in a clean environment with `pip`: smoke test passed, 109 tests passed, demo worked.

Earlier, six bugs were planted on purpose (wrong slot, wrong rotation, leaked query and so on). The test suite caught all six, and the code was restored.

## Commands

```bash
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
- [ ] Nothing has been pushed. Publishing the repository is your decision.
