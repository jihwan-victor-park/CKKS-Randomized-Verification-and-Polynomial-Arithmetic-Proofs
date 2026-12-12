# Superseded v3 runs (kept, not deleted)

Each file here was replaced in `results/v3/raw/` for a stated reason. Nothing was edited.

## `architectures_full_run_1.csv`

The first full E1–E3 run. Its FiQA rows were measured while the machine was swapping heavily
(33.5 of 34.8 GB of swap in use when read with sysctl during the run, on battery, load average about 4.8). FiQA was rerun in two
passes (`architectures_fiqa_rerun_abc.csv`, `architectures_fiqa_rerun_d.csv`). The rule, fixed
before the rerun, was that a rerun replaces the original only if its IQR/median is lower for
every architecture. It was, so `architectures_combined.csv` uses the rerun for FiQA and run 1
for email. `benchmarks/v3_combine.py` records the comparison in `architectures_combined.json`.

## `run1_daily_*` (daily routing, first run)

Router decisions were correct, but the audit reported one leak (`t104-090`), which was a false
positive. The workload generator had drawn the same FiQA question twice on that day: once as a
PUBLIC task (`t104-036`, correctly routed to A, which sends the text) and once as CONFIDENTIAL
(routed to C, which sends only ciphertexts). A substring audit cannot tell them apart. The
generator now draws research questions without replacement within a day
(`src/ciphersearch/workloads/tasks.py`). The audit also reports, separately, any sensitive
text that was also issued as a public task.

This run also showed that every hide-access task was held. D's measured FiQA latency (5.45 s)
is just above the default 5 s task budget, which was fixed before any measurement. The budget
was kept. Run 2 added one separately labelled day (`n100_s0.5_hidden10s`) with a 10 s budget for
hide-access tasks only.

## `run2_daily_*` (daily routing, second run)

Superseded because the leak audit's text matcher was wrong. It searched for the task text
inside `json.dumps(observation)`, which escapes typographic quotes and double quotes. In the
FiQA query set, 36 of 648 questions contain such characters, so a leak of one of them would
have gone unnoticed. The matcher now compares against decoded string values
(`benchmarks/v3_common.py: observed_any`). The routing decisions are deterministic and
unchanged. The audit was re-executed in run 3, which is the run in `results/v3/raw/`.

## Exposure audit (`exposure_audit*.json`)

The same matcher bug affected the per-endpoint exposure audit in `v3_architectures.py`. For
FiQA it reported that `/plain_search` saw the query text in 58 of 64 requests. In fact,
architecture A sends the text in every request: the 6 misses were questions with typographic
quotes. The original audit files are kept. The audit was re-executed with the fixed matcher and
written to `exposure_audit_auditfix_*.json`. The paper reports only the re-executed audit.
Latency rows from those audit runs (`architectures_auditfix_*.csv`) are not used in the paper,
because the paper's latency numbers were fixed by the rule above.
