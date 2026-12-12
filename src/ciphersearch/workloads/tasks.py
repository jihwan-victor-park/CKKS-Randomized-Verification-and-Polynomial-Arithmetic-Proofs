"""Daily task mixes for an AI agent: which tasks a user might issue in one day.

A mix is defined by its size and the share s of SENSITIVE tasks. Sensitive tasks are 70%
personal-data tasks (email, memory, scheduling, finance; data on the device) and 30%
confidential research queries against a remote corpus, a third of which also require the
fetched document ids to stay hidden. The rest are public research queries. Text comes from
the labelled query sets, so every semantic task has relevance judgements.

These proportions are illustrative assumptions, not measurements of real usage; results are
reported for several values of s.

Research questions are drawn without replacement within a day (until the pool runs out), so
the same question is not issued once as public and once as confidential on the same day. If it
were, the provider would legitimately see the text through the public task, and the
confidential copy would protect nothing. Version 1 of this generator allowed that; see
results/v3/raw/other_runs/run1_*.
"""

from __future__ import annotations

import random

from ..agent.policy import Sensitivity, Source, Task

STRUCTURED = {
    "scheduling": ["events needing preparation tomorrow", "overlapping meetings this week"],
    "finance": ["recurring subscriptions and bills", "transportation transactions",
                "reimbursable expenses for the Boston trip"],
}


def make_day(n: int, sensitive_share: float, pools: dict[str, list[dict]], seed: int,
             research_source: Source = Source.REMOTE_PUBLIC) -> list[Task]:
    """pools: 'email', 'memory', 'series' (meeting-notes queries), 'research' query dicts."""
    rng = random.Random(seed)
    tasks = []
    unused_research = list(pools["research"])

    def draw_research() -> dict:
        nonlocal unused_research
        if not unused_research:  # pool exhausted: allow repeats
            unused_research = list(pools["research"])
        return unused_research.pop(rng.randrange(len(unused_research)))

    for i in range(n):
        tid = f"t{seed}-{i:03d}"
        if rng.random() < sensitive_share:
            if rng.random() < 0.7:
                category = rng.choice(["email", "memory", "scheduling", "finance"])
                if category in ("scheduling", "finance") and (category == "finance" or rng.random() < 0.5):
                    text = rng.choice(STRUCTURED[category])
                    tasks.append(Task(tid, category, "structured", text, Source.LOCAL_PRIVATE,
                                      Sensitivity.PRIVATE, corpus=category))
                    continue
                pool = "series" if category == "scheduling" else category
                q = rng.choice(pools[pool])
                corpus = "email" if category == "email" else "memory"
                tasks.append(Task(tid, category, "semantic", q["text"], Source.LOCAL_PRIVATE,
                                  Sensitivity.PRIVATE, corpus=corpus, meta={"query": q["id"]}))
            else:
                q = draw_research()
                tasks.append(Task(tid, "research", "semantic", q["text"], research_source,
                                  Sensitivity.CONFIDENTIAL, hide_access_pattern=rng.random() < 1 / 3,
                                  integrity="audited", min_ndcg=0.55, corpus="fiqa",
                                  meta={"query": q["id"]}))
        else:
            q = draw_research()
            tasks.append(Task(tid, "research", "semantic", q["text"], research_source,
                              Sensitivity.PUBLIC, corpus="fiqa", min_ndcg=0.5, meta={"query": q["id"]}))
    return tasks
