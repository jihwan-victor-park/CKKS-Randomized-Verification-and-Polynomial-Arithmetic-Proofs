"""Privacy router: privacy as a hard constraint, local deterministic decisions."""

from __future__ import annotations

import socket

import pytest

from ciphersearch.agent.costs import Prices, Usage, amortized, cost
from ciphersearch.agent.policy import (EXPOSES, Arch, Capabilities, Sensitivity, Source, Task,
                                       escalate, feasibility)
from ciphersearch.agent.router import Estimate, Router

# cheap remote plaintext, pricier CKKS, priciest PIR; local cheapest when allowed
USAGE = {Arch.CONVENTIONAL: Usage(5, 1, 200, 8_000, 10), Arch.LOCAL: Usage(0, 8, 0, 0, 8),
         Arch.CKKS: Usage(70, 10, 160_000, 140_000, 90), Arch.CKKS_PIR: Usage(2_000, 30, 1.2e6, 6.5e5, 2_500)}


def estimator(task, arch):
    return Estimate(USAGE[arch], ndcg=0.56 if arch in (Arch.CKKS, Arch.CKKS_PIR) else 0.59, dimension=256)


CAPS = Capabilities(remote_corpora={"fiqa"}, pir_corpora={"fiqa"})


def research(text="What is an index fund?", level=Sensitivity.PUBLIC, **kw):
    return Task("r", "research", "semantic", text, Source.REMOTE_PUBLIC, level, corpus="fiqa", **kw)


def personal(level=Sensitivity.PRIVATE, kind="semantic"):
    return Task("p", "email", kind, "interview logistics", Source.LOCAL_PRIVATE, level, corpus="email")


def test_private_records_never_leave_the_device():
    d = Router(CAPS, estimator).decide(personal())
    assert d.arch == Arch.LOCAL
    for arch in (Arch.CONVENTIONAL, Arch.CKKS, Arch.CKKS_PIR):
        assert "private records" in d.excluded[arch]


def test_unknown_sensitivity_is_local_or_held():
    assert Router(CAPS, estimator).decide(personal(Sensitivity.UNKNOWN)).arch == Arch.LOCAL
    licensed = Task("x", "research", "semantic", "chip capex", Source.REMOTE_LICENSED,
                    Sensitivity.UNKNOWN, corpus="fiqa")
    d = Router(CAPS, estimator).decide(licensed)
    # held: local is impossible (licensed corpus) and every remote architecture is excluded;
    # the first applicable reason is reported, so not every reason names authorization
    assert d.arch is None and set(d.excluded) == set(Arch)
    assert "copied" in d.excluded[Arch.LOCAL]
    assert any("authorization" in r for r in d.excluded.values())


def test_confidential_query_never_goes_in_plaintext_even_if_cheapest():
    d = Router(CAPS, estimator).decide(research(level=Sensitivity.CONFIDENTIAL))
    assert d.arch == Arch.CKKS
    assert "query_text" in d.excluded[Arch.CONVENTIONAL]


def test_hidden_access_pattern_requires_pir():
    d = Router(CAPS, estimator).decide(research(level=Sensitivity.CONFIDENTIAL, hide_access_pattern=True))
    assert d.arch == Arch.CKKS_PIR and "fetched_ids" in d.excluded[Arch.CKKS]


def test_public_task_takes_the_cheapest():
    assert Router(CAPS, estimator).decide(research()).arch == Arch.CONVENTIONAL


def test_local_replica_wins_when_available():
    caps = Capabilities(local_replica={"fiqa"}, remote_corpora={"fiqa"}, pir_corpora={"fiqa"})
    assert Router(caps, estimator).decide(research(level=Sensitivity.CONFIDENTIAL)).arch == Arch.LOCAL


@pytest.mark.parametrize("text,reason", [
    ("Should we put $5 million into this?", "money amount"),
    ("How exposed is my portfolio to rates?", "first-person financial intent"),
    ("We are considering a position in chips", "first-person financial intent"),
    ("Cobaltrail capex outlook", "watchlist"),
])
def test_escalation_raises_public_to_confidential(text, reason):
    level, why = escalate(research(text), confidential_terms=("Cobaltrail",))
    assert level == Sensitivity.CONFIDENTIAL and any(reason in w for w in why)
    assert Router(CAPS, estimator, confidential_terms=("Cobaltrail",)).decide(research(text)).arch != Arch.CONVENTIONAL


def test_escalation_never_lowers():
    level, _ = escalate(personal(Sensitivity.PUBLIC))  # source is local private data
    assert level == Sensitivity.PRIVATE
    level, _ = escalate(research("plain question", Sensitivity.CONFIDENTIAL))
    assert level == Sensitivity.CONFIDENTIAL


def test_budget_and_quality_constraints_exclude():
    d = Router(CAPS, estimator).decide(research(level=Sensitivity.CONFIDENTIAL, hide_access_pattern=True,
                                                latency_budget_ms=1_000))
    assert d.arch is None and "budget" in d.excluded[Arch.CKKS_PIR]
    d = Router(CAPS, estimator).decide(research(level=Sensitivity.CONFIDENTIAL, min_ndcg=0.58))
    assert d.arch is None and "nDCG" in d.excluded[Arch.CKKS]


def test_audited_integrity_excludes_plaintext_remote():
    reasons = feasibility(research(integrity="audited"), Sensitivity.PUBLIC, CAPS)
    assert reasons[Arch.CONVENTIONAL] and reasons[Arch.CKKS] is None


def test_structured_tasks_are_never_sent_encrypted():
    task = Task("s", "finance", "structured", "transport", Source.REMOTE_PUBLIC, Sensitivity.PUBLIC, corpus="fiqa")
    reasons = feasibility(task, Sensitivity.PUBLIC, CAPS)
    assert "not implemented" in reasons[Arch.CKKS]


def test_router_makes_no_network_calls(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("router opened a socket")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    r = Router(CAPS, estimator)
    for t in (personal(), research(), research(level=Sensitivity.CONFIDENTIAL, hide_access_pattern=True)):
        r.decide(t)


def test_decisions_are_deterministic():
    r = Router(CAPS, estimator)
    t = research(level=Sensitivity.CONFIDENTIAL)
    assert len({r.decide(t).to_dict().__repr__() for _ in range(5)}) == 1


def test_exposure_table_is_monotone():
    assert EXPOSES[Arch.LOCAL] < EXPOSES[Arch.CKKS_PIR] < EXPOSES[Arch.CKKS] < EXPOSES[Arch.CONVENTIONAL]


def test_cost_arithmetic():
    p = Prices(server_vcpu_hour=3.6, egress_per_gb=1.0, client_active_watts=1000.0, electricity_kwh=1.0)
    c = cost(Usage(server_cpu_ms=1000, client_cpu_ms=3.6e6, download_bytes=1e9), p)
    assert c["server_compute"] == pytest.approx(1e-3) and c["egress"] == pytest.approx(1.0)
    assert c["client_energy"] == pytest.approx(1.0)
    a = amortized(Usage(server_cpu_ms=1000), Usage(download_bytes=1e9), queries=10, p=p)
    assert a["total"] == pytest.approx(10e-3 + 1.0) and a["per_query"] == pytest.approx((10e-3 + 1.0) / 10)
