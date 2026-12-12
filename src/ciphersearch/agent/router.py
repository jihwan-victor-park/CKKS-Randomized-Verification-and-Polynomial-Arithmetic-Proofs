"""Deterministic, local, privacy-constrained router.

    feasible(t) = { a : a reveals nothing t forbids,  a is available for t's data,
                        a provides t's required integrity,
                        latency_est(a, t) <= budget(t),  quality_est(a, t) >= min(t) }
    choice(t)   = argmin_{a in feasible(t)}  C(a, t)        (ties: less exposure wins)

C is the modelled dollar cost per task (costs.py). If feasible(t) is empty, the task is
held and the reasons are shown; nothing is sent anywhere as a fallback.

The router reads only the task object and local tables of measurements. It makes no
network call and uses no language model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .costs import Prices, Usage, cost
from .policy import (EXPOSES, LABEL, Arch, Capabilities, Sensitivity, Source, Task, escalate,
                     feasibility)

EXPOSURE_ORDER = [Arch.LOCAL, Arch.CKKS_PIR, Arch.CKKS, Arch.CONVENTIONAL]


@dataclass
class Estimate:
    usage: Usage
    ndcg: float | None = None      # expected nDCG@10 at the chosen dimension (semantic tasks)
    dimension: int | None = None
    note: str = ""


@dataclass
class Decision:
    task_id: str
    arch: Arch | None
    sensitivity: Sensitivity
    sensitivity_reasons: list[str]
    excluded: dict[Arch, str]
    estimates: dict[Arch, dict] = field(default_factory=dict)
    explanation: str = ""
    stays_local: str = ""
    sent_remote: str = ""

    def to_dict(self) -> dict:
        return {"task": self.task_id, "arch": self.arch.value if self.arch else None,
                "sensitivity": self.sensitivity.name, "sensitivity_reasons": self.sensitivity_reasons,
                "excluded": {a.value: r for a, r in self.excluded.items()},
                "estimates": {a.value: e for a, e in self.estimates.items()},
                "explanation": self.explanation, "stays_local": self.stays_local,
                "sent_remote": self.sent_remote}


def describe_flow(arch: Arch, task: Task) -> tuple[str, str]:
    """(what stays on the device, what the retrieval provider receives)."""
    if arch == Arch.LOCAL:
        if task.source == Source.LOCAL_PRIVATE:
            return "task text, embedding, records and results", "nothing"
        return ("task text, embedding, scores and results",
                "nothing per query (the corpus was downloaded once; the provider saw that download)")
    if arch == Arch.CONVENTIONAL:
        return "nothing about this query", "task text; it computes the embedding, scores and results"
    if arch == Arch.CKKS:
        return ("task text, plaintext embedding, scores and ranking",
                "a CKKS-encrypted embedding, then the ids of the fetched records (Merkle-checked)")
    return ("task text, plaintext embedding, scores, ranking and which records were chosen",
            "a CKKS-encrypted embedding and BFV-encrypted PIR selections; it sees how many "
            "records were fetched, not which")


class Router:
    def __init__(self, caps: Capabilities, estimator: Callable[[Task, Arch], Estimate | None],
                 prices: Prices = Prices(), confidential_terms: tuple[str, ...] = ()) -> None:
        self.caps, self.estimator, self.prices = caps, estimator, prices
        self.confidential_terms = confidential_terms

    def decide(self, task: Task) -> Decision:
        level, why = escalate(task, self.confidential_terms)
        excluded = {a: r for a, r in feasibility(task, level, self.caps).items() if r}
        estimates: dict[Arch, dict] = {}
        for arch in Arch:
            if arch in excluded:
                continue
            est = self.estimator(task, arch)
            if est is None:
                excluded[arch] = "no measurement for this configuration"
                continue
            dollars = cost(est.usage, self.prices)["total"]
            estimates[arch] = {"latency_ms": est.usage.latency_ms, "cost_usd": dollars,
                               "ndcg": est.ndcg, "dimension": est.dimension, "note": est.note}
            if est.usage.latency_ms > task.latency_budget_ms:
                excluded[arch] = (f"estimated latency {est.usage.latency_ms:.0f} ms exceeds the "
                                  f"{task.latency_budget_ms:.0f} ms budget")
            elif task.kind == "semantic" and est.ndcg is not None and est.ndcg < task.min_ndcg:
                excluded[arch] = f"expected nDCG@10 {est.ndcg:.3f} below the required {task.min_ndcg:.3f}"
        feasible = [a for a in EXPOSURE_ORDER if a not in excluded]
        if not feasible:
            return Decision(task.id, None, level, why, excluded, estimates,
                            "held: no architecture satisfies every constraint", "everything", "nothing")
        best = min(feasible, key=lambda a: (round(estimates[a]["cost_usd"], 12), EXPOSURE_ORDER.index(a)))
        others = [a for a in feasible if a != best]
        explanation = (f"{LABEL[best]}: cheapest of {len(feasible)} feasible "
                       f"(${estimates[best]['cost_usd']:.2e}/task, ~{estimates[best]['latency_ms']:.0f} ms)")
        if others:
            explanation += "; also feasible: " + ", ".join(LABEL[a] for a in others)
        stays, sent = describe_flow(best, task)
        return Decision(task.id, best, level, why, excluded, estimates, explanation, stays, sent)


def exposure_of(arch: Arch | None) -> set[str]:
    return set() if arch is None else set(EXPOSES[arch])
