"""E4: privacy-aware routing of daily AI-agent workloads.

1. Build the router's estimator from MEASURED per-query results (architectures_combined.csv,
   v3 quality and structured-task results, v1 dimension trade-off for other CKKS dimensions).
2. EXECUTE hybrid days for real (personal data local, research corpus at an emulated provider
   process with CKKS + PIR): 10, 50, 100 tasks at s = 0.5, and 100 tasks at s = 0.2 and 0.8.
   After each day, audit the provider's observation log for any sensitive task text.
   Every task keeps the pre-set 5 s latency budget, except one additional, separately labelled
   day (`n100_s0.5_hidden10s`) in which hide-access tasks accept 10 s. At FiQA scale, D's
   measured latency (5.45 s) is just above 5 s, so under the default budget those tasks are held.
3. MODEL whole-day totals for single-architecture policies (and 500-task days) from the same
   per-query measurements. These rows are labelled `modelled`.

Scenario: the research corpus (FiQA) is remote and NOT copied to the device (S1). A second
pass records what the router would do if a verified local replica existed (S2), router only.

    python benchmarks/v3_daily.py
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from common import ROOT
from v3_common import observed_any, RAW, RUNTIME, corpus_at, provider, write_csv, write_subset
from ciphersearch.agent.backends import (LocalRetriever, ProviderClient, QueryEmbedder,
                                         build_trusted_state, default_tolerances, run_local)
from ciphersearch.agent.costs import Prices, Usage, cost
from ciphersearch.agent.policy import Arch, Capabilities, Sensitivity, Source, escalate, feasibility
from ciphersearch.agent.router import Estimate, Router
from ciphersearch.metrics import ndcg_at_k
from ciphersearch.workloads import PersonalDatabase, generate_calendar, generate_transactions
from ciphersearch.workloads.synthetic import TODAY
from ciphersearch.workloads.tasks import make_day

CKKS_D, FETCH = 256, 5
WATCHLIST = ("Cobaltrail", "Lumen Ridge")  # example user-maintained confidential terms
ARCH_OF = {"A_conventional": Arch.CONVENTIONAL, "B_local": Arch.LOCAL, "C_ckks": Arch.CKKS,
           "D_ckks_pir": Arch.CKKS_PIR}


class MeasuredEstimator:
    """Per-query Usage from measurements. Picks the smallest dimension meeting min_ndcg."""

    def __init__(self) -> None:
        arch = pd.read_csv(RAW / "architectures_combined.csv")
        self.med = arch.groupby(["corpus", "size", "arch", "dimension"]).median(numeric_only=True)
        q = pd.read_csv(RAW / "quality_by_dimension.csv")
        q = q[q.family == "ALL"]
        self.quality = {(r.corpus, int(r.size), int(r.dimension)): r.ndcg10 for r in q.itertuples()}
        self.structured = {r.task: r.latency_ms_median for r in pd.read_csv(RAW / "structured_tasks.csv").itertuples()}
        v1 = pd.read_csv(ROOT / "results" / "summaries" / "dimension_tradeoff.csv")
        v1 = v1[v1.method == "diagonal"].set_index("original_dimension")["server_eval_ms_median"]
        self.ckks_extra = {int(d): float(v1[d] - v1[CKKS_D]) for d in v1.index}  # vs d=256, FiQA M=5000

    def _row(self, corpus, size, arch, d) -> Usage:
        r = self.med.loc[(corpus, size, arch, d)]
        return Usage(r.server_cpu_ms, r.client_cpu_ms, r.upload_bytes, r.download_bytes, r.latency_ms)

    def __call__(self, task, arch: Arch) -> Estimate | None:
        if task.kind == "structured":
            if arch != Arch.LOCAL:
                return None
            first = task.text.split()[0]
            matches = [v for k, v in self.structured.items() if k.split()[0].rstrip(",") == first]
            if not matches:
                return None
            ms = float(np.median(matches))
            return Estimate(Usage(0, ms, 0, 0, ms), note="SQLite on device")
        corpus, size = ("fiqa", 5000) if task.corpus == "fiqa" else ("email", 10_000)
        qual_corpus, qual_size = (("memory", 2000) if task.corpus == "memory" else (corpus, size))
        name = {Arch.CONVENTIONAL: "A_conventional", Arch.LOCAL: "B_local", Arch.CKKS: "C_ckks",
                Arch.CKKS_PIR: "D_ckks_pir"}[arch]
        dims = (64, 128, 256, 512, 768) if arch in (Arch.CKKS, Arch.CKKS_PIR) else (768,)
        for d in dims:
            ndcg = self.quality.get((qual_corpus, qual_size, d))
            if ndcg is None or ndcg + 1e-12 < task.min_ndcg:
                continue
            base_d = CKKS_D if arch in (Arch.CKKS, Arch.CKKS_PIR) else 768
            try:
                u = self._row(corpus, size, name, base_d)
            except KeyError:
                return None
            if arch in (Arch.CKKS, Arch.CKKS_PIR) and d != CKKS_D:
                if corpus != "fiqa" or d not in self.ckks_extra:
                    continue
                extra = max(self.ckks_extra[d], -u.server_cpu_ms * 0.9)
                u = Usage(u.server_cpu_ms + extra, u.client_cpu_ms, u.upload_bytes, u.download_bytes,
                          u.latency_ms + extra)
            note = "" if qual_corpus == corpus else f"latency from {corpus} M={size}"
            return Estimate(u, ndcg, d, note)
        return None


def run_structured(db: PersonalDatabase, fin: dict, text: str):
    t0 = time.perf_counter()
    if text.startswith("events needing"):
        out = db.needs_preparation(TODAY + timedelta(days=1))
    elif text.startswith("overlapping"):
        out = db.overlapping_events(TODAY, TODAY + timedelta(days=7))
    elif text.startswith("recurring"):
        out = db.recurring_merchants()
    elif text.startswith("transportation"):
        out = db.by_category("transport")
    else:
        t = fin["truth"]["trips"][0]
        out = db.reimbursable(t["city"], date.fromisoformat(t["start"]), date.fromisoformat(t["end"]))
    return out, (time.perf_counter() - t0) * 1e3


def main() -> None:
    prices = Prices()
    est = MeasuredEstimator()
    email, memory, fiqa = corpus_at("email", 10_000), corpus_at("memory", None), corpus_at("fiqa", None)
    pools = {"email": email["queries"], "memory": [q for q in memory["queries"] if q["family"] != "series"],
             "series": [q for q in memory["queries"] if q["family"] == "series"], "research": fiqa["queries"]}
    lookup = {c["name"]: c for c in (email, memory, fiqa)}
    qpos = {c["name"]: {q["id"]: i for i, q in enumerate(c["queries"])} for c in (email, memory, fiqa)}

    caps_s1 = Capabilities(remote_corpora={"fiqa"}, pir_corpora={"fiqa"})
    caps_s2 = Capabilities(local_replica={"fiqa"}, remote_corpora={"fiqa"}, pir_corpora={"fiqa"})
    router = Router(caps_s1, est, prices, WATCHLIST)
    router_s2 = Router(caps_s2, est, prices, WATCHLIST)

    executed_days = [(10, 0.5, 101, None), (50, 0.5, 102, None), (100, 0.2, 103, None),
                     (100, 0.5, 104, None), (100, 0.8, 105, None), (100, 0.5, 104, HIDDEN_BUDGET_MS)]
    dataset, emb_path = write_subset(fiqa)
    trusted_dir = RUNTIME / "daily_fiqa"
    if trusted_dir.exists():
        shutil.rmtree(trusted_dir)
    state, _ = build_trusted_state(trusted_dir, fiqa["doc_ids"], fiqa["doc_texts"], fiqa["embeddings"],
                                   "fiqa-5000-v3", "v3 fiqa", (CKKS_D,), challenges=1200)
    embedder = QueryEmbedder()
    embedder("warm up")
    local = {"email": LocalRetriever(email["embeddings"], email["doc_texts"]),
             "memory": LocalRetriever(memory["embeddings"], memory["doc_texts"])}
    for r in local.values():
        r.prepare(768)
    fin = generate_transactions()
    db = PersonalDatabase(generate_calendar(), fin["transactions"])

    decisions, audits, examples = [], [], []
    with provider(dataset, emb_path, "fiqa-5000-v3", pir=True, record_bytes=12_288) as (url, _pid):
        pc = ProviderClient(url)
        ckks = pc.ckks_client(state, default_tolerances(ROOT), CKKS_D, "diagonal")
        pc.open_pir()
        seen_before = 0
        for n, share, seed, hidden_budget in executed_days:
            tasks = with_hidden_budget(make_day(n, share, pools, seed), hidden_budget)
            day = f"n{n}_s{share}" + ("_hidden10s" if hidden_budget else "")
            for task in tasks:
                d = router.decide(task)
                d2 = router_s2.decide(task)
                row = {"day": day, "n": n, "share": share, "task": task.id,
                       "category": task.category, "kind": task.kind,
                       "declared": task.sensitivity.name, "effective": d.sensitivity.name,
                       "escalated": d.sensitivity > task.sensitivity,
                       "hide_access": task.hide_access_pattern, "arch": d.arch.value if d.arch else "held",
                       "arch_if_replica": d2.arch.value if d2.arch else "held",
                       "feasible": "|".join(a.value for a in Arch if a not in d.excluded),
                       "est_cost_usd": d.estimates.get(d.arch, {}).get("cost_usd") if d.arch else None,
                       "est_latency_ms": d.estimates.get(d.arch, {}).get("latency_ms") if d.arch else None}
                t0 = time.perf_counter()
                if d.arch is None:
                    r = None
                elif task.kind == "structured":
                    _, ms = run_structured(db, fin, task.text)
                    row.update(latency_ms=ms, client_cpu_ms=ms, server_cpu_ms=0, upload_bytes=0, download_bytes=0)
                    r = None
                elif d.arch == Arch.LOCAL:
                    r = run_local(embedder, local[task.corpus], task.text, 10, 768, FETCH)
                elif d.arch == Arch.CONVENTIONAL:
                    r = pc.plain_search(task.text, 10, d.estimates[d.arch]["dimension"] or 768, FETCH,
                                        state.manifest)
                else:
                    r = pc.run_ckks(ckks, embedder, task.text, 10, "diagonal", FETCH,
                                    pir=d.arch == Arch.CKKS_PIR)
                if r is not None:
                    row.update(latency_ms=r.latency_ms, client_cpu_ms=r.client_cpu_ms,
                               server_cpu_ms=r.server_cpu_ms, upload_bytes=r.upload_bytes,
                               download_bytes=r.download_bytes, accepted=r.accepted,
                               records_verified=r.records_verified)
                    c = lookup[task.corpus]
                    if r.ids and task.meta.get("query") in qpos[task.corpus]:
                        rel = c["qrels"][task.meta["query"]]
                        row["ndcg10"] = ndcg_at_k([c["doc_ids"][i] for i in r.ids], rel, 10)
                row["wall_ms"] = (time.perf_counter() - t0) * 1e3
                if row.get("latency_ms") is not None:
                    row["measured_cost_usd"] = cost(Usage(row["server_cpu_ms"], row["client_cpu_ms"],
                                                          row["upload_bytes"], row["download_bytes"]), prices)["total"]
                decisions.append(row)
                if len(examples) < 40 and (task.category in ("research",) or len(examples) < 12):
                    examples.append({"task": task.text, "category": task.category, **d.to_dict()})
            obs = pc.observations()[seen_before:]
            seen_before += len(obs)
            sensitive = [t for t in tasks if escalate(t, WATCHLIST)[0] >= Sensitivity.CONFIDENTIAL]
            public_texts = {t.text for t in tasks if escalate(t, WATCHLIST)[0] == Sensitivity.PUBLIC}
            also_public = [t.id for t in sensitive if t.text in public_texts]
            leaked = [t.id for t in sensitive if any(observed_any(o, [t.text]) for o in obs)]
            hidden = [t for t in tasks if t.hide_access_pattern]
            day_rows = [x for x in decisions if x["day"] == day]
            audits.append({"day": day, "tasks": n, "sensitive_tasks": len(sensitive),
                           "sensitive_texts_seen_by_provider": len(leaked), "leaked_task_ids": leaked,
                           "sensitive_texts_also_issued_as_public_tasks": also_public,
                           "hidden_access_budget_ms": hidden_budget,
                           "provider_requests": {e: sum(o["endpoint"] == e for o in obs)
                                                 for e in sorted({o["endpoint"] for o in obs})},
                           "plain_search_requests": sum(o["endpoint"] == "/plain_search" for o in obs),
                           "tasks_routed_A": sum(x["arch"] == Arch.CONVENTIONAL.value for x in day_rows),
                           "records_requests": sum(o["endpoint"] == "/records" for o in obs),
                           "tasks_routed_C": sum(x["arch"] == Arch.CKKS.value for x in day_rows),
                           "hide_access_tasks": len(hidden),
                           "hide_access_tasks_routed_C": sum(1 for x in day_rows if x["hide_access"]
                                                              and x["arch"] == Arch.CKKS.value),
                           "hide_access_tasks_routed_D": sum(1 for x in day_rows if x["hide_access"]
                                                              and x["arch"] == Arch.CKKS_PIR.value),
                           "hide_access_tasks_held": sum(1 for x in day_rows if x["hide_access"]
                                                         and x["arch"] == "held"),
                           "pir_requests": sum(o["endpoint"] == "/pir" for o in obs),
                           "rekeys": ckks.rekeys})
            print(f"[daily] executed {day}: leaked={len(leaked)} also_public={len(also_public)}", flush=True)

    write_csv("daily_decisions", decisions, {"scenario": "S1: research corpus remote, no local replica",
                                             "watchlist": WATCHLIST, "prices": prices.to_dict()})
    (RAW / "daily_privacy_audit.json").write_text(json.dumps(audits, indent=2))
    (RAW / "router_examples.json").write_text(json.dumps(examples, indent=2, default=str))

    # ---- modelled policies ---------------------------------------------------------------
    enc_db = pd.read_csv(RAW / "encrypted_database.csv") if (RAW / "encrypted_database.csv").exists() else None
    summary = []
    for n in (10, 50, 100, 500):
        for share in (0.2, 0.5, 0.8):
            base_tasks = make_day(n, share, pools, seed=7000 + n + int(share * 10))
            for policy in ("hybrid_S1", "hybrid_S1_hidden10s", "hybrid_S2_replica", "all_conventional",
                           "all_local", "all_encrypted"):
                tasks = with_hidden_budget(base_tasks, HIDDEN_BUDGET_MS if policy.endswith("10s") else None)
                tot, lat, violations, unsupported, held = Usage(), [], 0, 0, 0
                for task in tasks:
                    level, _ = escalate(task, WATCHLIST)
                    if policy.startswith("hybrid"):
                        dec = (router_s2 if policy == "hybrid_S2_replica" else router).decide(task)
                        arch = dec.arch
                        if arch is None:
                            held += 1
                            continue
                    else:
                        arch = {"all_conventional": Arch.CONVENTIONAL, "all_local": Arch.LOCAL}.get(policy)
                        if policy == "all_encrypted":
                            arch = Arch.CKKS_PIR
                    reason = feasibility(task, level, caps_s2 if policy in ("all_local", "hybrid_S2_replica")
                                         else caps_s1)[arch]
                    if policy == "all_encrypted" and task.source == Source.LOCAL_PRIVATE:
                        if task.kind == "structured" or enc_db is None:
                            unsupported += 1
                            continue
                        e = enc_db[(enc_db["mode"] == "ct_x_ct") & (enc_db["documents"] == enc_db["documents"].max())]
                        q = est._row("email", 10_000, "C_ckks", CKKS_D)
                        server_ms = float(e["eval_ms"].median())
                        u = Usage(server_ms, q.client_cpu_ms, q.upload_bytes, float(e["result_bytes"].median()),
                                  q.latency_ms - q.server_cpu_ms + server_ms)
                    else:
                        if reason and ("would upload" in reason or "provider would observe" in reason
                                       or "unknown" in reason):
                            violations += 1
                        elif reason:
                            unsupported += 1
                            continue
                        e_ = est(task, arch) or est(_relaxed(task), arch)
                        if e_ is None:
                            unsupported += 1
                            continue
                        u = e_.usage
                    tot = tot + u
                    lat.append(u.latency_ms)
                c = cost(tot, prices)
                summary.append({"n": n, "share": share, "policy": policy, "label": "modelled",
                                "violations": violations, "unsupported": unsupported, "held": held,
                                "cost_usd_day": c["total"], "server_compute_usd": c["server_compute"],
                                "egress_usd": c["egress"], "client_energy_usd": c["client_energy"],
                                "server_cpu_s": tot.server_cpu_ms / 1e3, "client_cpu_s": tot.client_cpu_ms / 1e3,
                                "upload_mb": tot.upload_bytes / 1e6, "download_mb": tot.download_bytes / 1e6,
                                "latency_s_sum": sum(lat) / 1e3,
                                "latency_ms_p95": float(np.percentile(lat, 95)) if lat else float("nan")})
    write_csv("daily_policies", summary, {"note": "modelled from per-query measurements",
                                          "prices": prices.to_dict()})
    print("[daily] done")


HIDDEN_BUDGET_MS = 10_000.0


def with_hidden_budget(tasks, budget_ms):
    """Give hide-access tasks a larger latency budget (None: keep every task's default)."""
    from dataclasses import replace
    if budget_ms is None:
        return tasks
    return [replace(t, latency_budget_ms=budget_ms) if t.hide_access_pattern else t for t in tasks]


def _relaxed(task):
    from dataclasses import replace
    return replace(task, min_ndcg=0.0)


if __name__ == "__main__":
    main()
