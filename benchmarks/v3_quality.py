"""Retrieval quality vs Matryoshka dimension, and structured-task correctness and latency.

Quality is computed with exact plaintext search. Encryption does not change rankings beyond
CKKS noise (top-10 agreement is measured separately in v3_architectures), so these numbers
are the quality every architecture achieves at a given dimension.

Structured tasks run in SQLite and are compared with ground truth computed independently in
plain Python (and, for finance, with the generator's labels).

    python benchmarks/v3_quality.py
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta

import numpy as np

from v3_common import corpus_at, write_csv
from ciphersearch.embeddings import truncate
from ciphersearch.metrics import ndcg_at_k, recall_at_k
from ciphersearch.plaintext import top_k
from ciphersearch.workloads import PersonalDatabase, generate_calendar, generate_transactions
from ciphersearch.workloads.structured import set_scores
from ciphersearch.workloads.synthetic import TODAY

DIMS = (64, 128, 256, 512, 768)


def bootstrap(values, n=2000, seed=0):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def quality_rows() -> list[dict]:
    rows = []
    for name, size in (("email", 100), ("email", 1000), ("email", 10_000), ("memory", None), ("fiqa", None)):
        c = corpus_at(name, size)
        for d in DIMS:
            docs = truncate(c["embeddings"], d)
            per_q = []
            for qi, q in enumerate(c["queries"]):
                ids, _ = top_k(docs @ truncate(c["query_embeddings"][qi], d), 10)
                ranked = [c["doc_ids"][i] for i in ids]
                rel = c["qrels"][q["id"]]
                per_q.append((q.get("family", ""), ndcg_at_k(ranked, rel, 10), recall_at_k(ranked, set(rel), 10)))
            for family in sorted({f for f, _, _ in per_q}) + ["ALL"]:
                sel = [(n, r) for f, n, r in per_q if family in ("ALL", f)]
                nd, rc = [s[0] for s in sel], [s[1] for s in sel]
                lo, hi = bootstrap(nd)
                rows.append({"corpus": name, "size": c["size"], "dimension": d, "family": family,
                             "queries": len(sel), "ndcg10": float(np.mean(nd)), "ndcg10_ci_low": lo,
                             "ndcg10_ci_high": hi, "recall10": float(np.mean(rc))})
        print(f"[quality] {name} M={c['size']} done", flush=True)
    return rows


def timed(fn, reps=50):
    out = fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return out, float(np.median(times))


def structured_rows() -> list[dict]:
    events = generate_calendar()
    fin = generate_transactions()
    db = PersonalDatabase(events, fin["transactions"])
    tomorrow = TODAY + timedelta(days=1)
    week_end = TODAY + timedelta(days=7)
    parse = datetime.fromisoformat

    truth_prep = sorted(e["id"] for e in events if e["needs_prep"] and parse(e["start"]).date() == tomorrow)
    truth_overlap = sorted((a["id"], b["id"]) for a in events for b in events
                           if a["id"] < b["id"] and TODAY <= parse(a["start"]).date() < week_end
                           and parse(a["start"]) < parse(b["end"]) and parse(b["start"]) < parse(a["end"]))
    rows = []
    tasks = [("scheduling", "events needing preparation tomorrow", lambda: db.needs_preparation(tomorrow), truth_prep),
             ("scheduling", "overlapping meetings this week",
              lambda: sorted(db.overlapping_events(TODAY, week_end)), truth_overlap),
             ("finance", "recurring subscriptions and bills", db.recurring_merchants,
              fin["truth"]["recurring_merchants"]),
             ("finance", "transportation transactions", lambda: db.by_category("transport"),
              fin["truth"]["transport_ids"])]
    for t in fin["truth"]["trips"]:
        a, b = date.fromisoformat(t["start"]), date.fromisoformat(t["end"])
        truth = fin["truth"]["reimbursable_ids"][t["trip"]]
        tasks.append(("finance", f"reimbursable, {t['city']} trip (date+category+city rule)",
                      lambda a=a, b=b, c=t["city"]: db.reimbursable(c, a, b), truth))
        tasks.append(("finance", f"reimbursable, {t['city']} trip (date+category only)",
                      lambda a=a, b=b, c=t["city"]: db.reimbursable(c, a, b, require_city=False), truth))
    for category, task, fn, truth in tasks:
        out, ms = timed(fn)
        rows.append({"category": category, "task": task, "latency_ms_median": ms, **set_scores(out, truth)})
    return rows


def main() -> None:
    write_csv("quality_by_dimension", quality_rows())
    write_csv("structured_tasks", structured_rows(),
              {"events": len(generate_calendar()), "transactions": len(generate_transactions()["transactions"])})


if __name__ == "__main__":
    main()
