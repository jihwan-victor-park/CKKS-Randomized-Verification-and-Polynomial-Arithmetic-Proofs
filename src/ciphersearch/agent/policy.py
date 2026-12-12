"""Task model, privacy policy and feasibility.

Privacy is a HARD CONSTRAINT. Each architecture is described by what a remote retrieval
provider can observe when it is used (`EXPOSES`). A task's sensitivity says which of those
observations are forbidden. Architectures that would reveal a forbidden item are removed
before cost is considered; nothing is traded against money.

Sensitivity can be raised by local, deterministic rules on the task text (`escalate`), never
lowered. If it is still UNKNOWN it is handled like PRIVATE: local only, or the task is held
for explicit authorization. No language model takes part in this decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Sensitivity(IntEnum):
    PUBLIC = 0        # neither the query nor the data needs protection
    CONFIDENTIAL = 1  # the query reveals intent (e.g. an investment interest); data may be public
    PRIVATE = 2       # the task reads the user's own records (mail, calendar, money, memory)
    UNKNOWN = 3       # not labelled: treated as PRIVATE


class Source(str, Enum):
    LOCAL_PRIVATE = "local_private"      # the user's own data, stored on the device
    REMOTE_PUBLIC = "remote_public"      # a provider's public corpus that may be downloaded
    REMOTE_LICENSED = "remote_licensed"  # a provider's corpus that may be queried, not copied


class Arch(str, Enum):
    CONVENTIONAL = "A_conventional"   # plaintext query to a remote retrieval service
    LOCAL = "B_local"                 # everything on the device
    CKKS = "C_ckks"                   # encrypted query; records fetched by index
    CKKS_PIR = "D_ckks_pir"           # encrypted query; records fetched with PIR


LABEL = {Arch.CONVENTIONAL: "A conventional remote", Arch.LOCAL: "B local",
         Arch.CKKS: "C CipherSearch (CKKS)", Arch.CKKS_PIR: "D CKKS + PIR"}

# What the REMOTE RETRIEVAL PROVIDER observes per query (honest-but-curious view). Items
# every architecture leaks to it when it is contacted at all: network identity, timing,
# number of requests. LOCAL contacts it only for an optional one-time bulk download.
OBSERVABLE = ("query_text", "query_embedding", "scores", "fetched_ids", "retrieved_text",
              "private_records", "timing_identity")
EXPOSES: dict[Arch, set[str]] = {
    Arch.CONVENTIONAL: {"query_text", "query_embedding", "scores", "fetched_ids",
                        "retrieved_text", "timing_identity"},
    Arch.CKKS: {"fetched_ids", "timing_identity"},
    Arch.CKKS_PIR: {"timing_identity"},
    Arch.LOCAL: set(),
}
# Running a task over the user's own records remotely would require uploading them.
UPLOADS_PRIVATE_RECORDS = {Arch.CONVENTIONAL: True, Arch.CKKS: True, Arch.CKKS_PIR: True,
                           Arch.LOCAL: False}


@dataclass
class Task:
    id: str
    category: str                    # email | scheduling | finance | research | memory
    kind: str                        # semantic | structured
    text: str
    source: Source
    sensitivity: Sensitivity = Sensitivity.UNKNOWN
    hide_access_pattern: bool = False   # fetched document ids must stay hidden too
    integrity: str = "none"             # none | authenticated | audited
    latency_budget_ms: float = 5_000.0
    min_ndcg: float = 0.0               # minimum nDCG@10 required (semantic tasks)
    corpus: str = ""                    # which corpus the task searches
    meta: dict = field(default_factory=dict)


# --- local sensitivity rules ----------------------------------------------------------------

_PATTERNS = {
    "money amount": re.compile(r"[$€£]\s?\d|\b\d+(\.\d+)?\s?(k|m|bn|million|billion)\b", re.I),
    "account or card number": re.compile(r"\b\d{8,19}\b"),
    "email address": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "phone number": re.compile(r"\+?\d[\d\s().-]{8,}\d"),
    "first-person financial intent": re.compile(
        r"\b(my|our)\s+(portfolio|position|positions|fund|watchlist|thesis|deal|investment|"
        r"holdings|salary|debt|loan|taxes)\b|\b(we|i)\s+(are|am)\s+(considering|evaluating|"
        r"looking at)\b", re.I),
    "health": re.compile(r"\b(diagnos\w*|prescription|therapy|medical|symptom\w*)\b", re.I),
}


def escalate(task: Task, confidential_terms: tuple[str, ...] = ()) -> tuple[Sensitivity, list[str]]:
    """Effective sensitivity and the reasons. Only raises, never lowers.

    `confidential_terms` is a user-maintained list (e.g. companies on a private watchlist).
    """
    level, reasons = task.sensitivity, []
    if task.source == Source.LOCAL_PRIVATE and level < Sensitivity.PRIVATE:
        level, reasons = Sensitivity.PRIVATE, reasons + ["reads the user's own records"]
    hits = [name for name, rx in _PATTERNS.items() if rx.search(task.text)]
    hits += [f"watchlist term '{t}'" for t in confidential_terms if t.lower() in task.text.lower()]
    if hits and level < Sensitivity.CONFIDENTIAL:
        level = Sensitivity.CONFIDENTIAL
    reasons += [f"text contains {h}" for h in hits]
    if level == Sensitivity.UNKNOWN:
        reasons.append("sensitivity unknown: handled as private")
    return level, reasons


# --- feasibility ----------------------------------------------------------------------------

@dataclass
class Capabilities:
    """What exists in this deployment (measured or configured, not assumed)."""

    local_replica: set[str] = field(default_factory=set)  # remote corpora copied to the device
    remote_corpora: set[str] = field(default_factory=set)
    pir_corpora: set[str] = field(default_factory=set)
    authorized_uploads: set[str] = field(default_factory=set)  # categories the user allowed


def forbidden_observations(level: Sensitivity, task: Task) -> set[str]:
    if level == Sensitivity.PUBLIC:
        return set()
    forbidden = {"query_text", "query_embedding", "scores", "retrieved_text"}
    if task.hide_access_pattern:
        forbidden.add("fetched_ids")
    if level >= Sensitivity.PRIVATE:
        forbidden |= {"private_records", "fetched_ids"}
    return forbidden


def feasibility(task: Task, level: Sensitivity, caps: Capabilities) -> dict[Arch, str | None]:
    """For each architecture: None if feasible, otherwise the reason it is excluded."""
    out: dict[Arch, str | None] = {}
    forbidden = forbidden_observations(level, task)
    for arch in Arch:
        reason = None
        leaks = EXPOSES[arch] & forbidden
        if arch == Arch.LOCAL:
            if task.source != Source.LOCAL_PRIVATE and task.corpus not in caps.local_replica:
                reason = ("corpus may not be copied to the device" if task.source == Source.REMOTE_LICENSED
                          else "no local copy of the corpus")
        else:
            if task.source == Source.LOCAL_PRIVATE:
                if level >= Sensitivity.PRIVATE and task.category not in caps.authorized_uploads:
                    reason = "would upload the user's private records"
                elif task.corpus not in caps.remote_corpora:
                    reason = "corpus is not hosted remotely"
            elif task.corpus not in caps.remote_corpora:
                reason = "corpus is not hosted remotely"
            if reason is None and leaks:
                reason = "provider would observe " + ", ".join(sorted(leaks))
            if reason is None and task.kind == "structured" and arch != Arch.CONVENTIONAL:
                reason = "encrypted structured queries are not implemented"
            if reason is None and arch == Arch.CKKS_PIR and task.corpus not in caps.pir_corpora:
                reason = "no PIR database for this corpus"
            if reason is None and task.integrity == "audited" and arch == Arch.CONVENTIONAL:
                reason = "no audit of plaintext remote scores"
        out[arch] = reason
    if level == Sensitivity.UNKNOWN:
        for arch in Arch:  # unknown: local only; if local is impossible, hold the task
            if arch != Arch.LOCAL:
                out[arch] = out[arch] or "sensitivity unknown: remote use needs explicit authorization"
    return out
