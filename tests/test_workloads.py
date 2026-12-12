"""Synthetic workloads: reproducible, labels consistent, structured answers exact."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta

from ciphersearch.workloads import (PersonalDatabase, generate_calendar, generate_emails,
                                    generate_memory, generate_transactions)
from ciphersearch.workloads.structured import set_scores
from ciphersearch.workloads.synthetic import TODAY
from ciphersearch.workloads.tasks import make_day


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def test_generators_are_deterministic():
    assert digest(generate_emails(500).to_dict()) == digest(generate_emails(500).to_dict())
    assert digest(generate_memory(300).to_dict()) == digest(generate_memory(300).to_dict())
    assert digest(generate_calendar()) == digest(generate_calendar())
    assert digest(generate_transactions()) == digest(generate_transactions())
    assert digest(generate_emails(500, seed=1).to_dict()) != digest(generate_emails(500).to_dict())


def test_every_query_has_relevant_documents_and_subsets_are_nested():
    corpus = generate_emails(2000)
    qrels = corpus.qrels()
    assert all(len(v) >= 2 for v in qrels.values())
    small, large = corpus.subset(200, 7), corpus.subset(1000, 7)
    assert set(small.doc_ids) <= set(large.doc_ids) <= set(corpus.doc_ids)
    for sub in (small, large):
        assert len(sub.doc_ids) == len({*sub.doc_ids})
        for q, rel in sub.qrels().items():  # whole groups kept: same relevant set as the full corpus
            assert set(rel) == set(qrels[q])


def test_fillers_reuse_thread_vocabulary():
    corpus = generate_emails(3000)
    fillers = [t for t, g in zip(corpus.doc_texts, corpus.doc_groups) if not g]
    companies = {g.split("|")[1] for g in corpus.doc_groups if g.startswith("interview")}
    assert any(c in t for t in fillers for c in companies)  # hard negatives exist


def test_structured_answers_match_independent_computation():
    events, fin = generate_calendar(), generate_transactions()
    db = PersonalDatabase(events, fin["transactions"])
    parse = datetime.fromisoformat
    tomorrow, end = TODAY + timedelta(days=1), TODAY + timedelta(days=7)
    assert db.needs_preparation(tomorrow) == [e["id"] for e in sorted(events, key=lambda e: e["start"])
                                              if e["needs_prep"] and parse(e["start"]).date() == tomorrow]
    brute = sorted((a["id"], b["id"]) for a in events for b in events if a["id"] < b["id"]
                   and TODAY <= parse(a["start"]).date() < end
                   and parse(a["start"]) < parse(b["end"]) and parse(b["start"]) < parse(a["end"]))
    assert sorted(db.overlapping_events(TODAY, end)) == brute
    assert set_scores(db.recurring_merchants(), fin["truth"]["recurring_merchants"])["exact"]
    assert set_scores(db.by_category("transport"), fin["truth"]["transport_ids"])["exact"]
    for t in fin["truth"]["trips"]:
        a, b = date.fromisoformat(t["start"]), date.fromisoformat(t["end"])
        truth = fin["truth"]["reimbursable_ids"][t["trip"]]
        assert set_scores(db.reimbursable(t["city"], a, b), truth)["exact"]
        loose = set_scores(db.reimbursable(t["city"], a, b, require_city=False), truth)
        assert loose["recall"] == 1.0  # the looser rule over-includes, never misses


def test_day_mix_respects_share_and_labels():
    pools = {"email": [{"id": "e", "text": "x"}], "memory": [{"id": "m", "text": "y"}],
             "series": [{"id": "s", "text": "z"}], "research": [{"id": "r", "text": "w"}]}
    day = make_day(400, 0.5, pools, seed=1)
    sensitive = sum(t.sensitivity.name != "PUBLIC" for t in day)
    assert 160 < sensitive < 240
    assert all(t.source.value == "local_private" for t in day if t.category != "research")
    assert make_day(50, 0.5, pools, 3)[7].text == make_day(50, 0.5, pools, 3)[7].text
