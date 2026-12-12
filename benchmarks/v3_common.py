"""Shared machinery for the v3 (everyday-AI-agent) experiments.

Results go to results/v3/raw (CSV + .env.json); v1 and v2 results are never touched.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from common import ROOT, environment  # noqa: F401  (also pins BLAS to one thread)
from ciphersearch.datasets import RetrievalDataset
from ciphersearch.workloads.synthetic import SemanticCorpus

V3 = ROOT / "results" / "v3"
RAW = V3 / "raw"
FIGURES = V3 / "figures"
WORK = ROOT / "data" / "workloads"
SUBSETS = WORK / "subsets"
RUNTIME = ROOT / "runtime" / "v3"


def write_csv(name: str, rows: list[dict], env_extra: dict | None = None) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    env = environment()
    if env_extra:
        env.update(env_extra)
    (RAW / f"{name}.env.json").write_text(json.dumps(env, indent=2, default=str))
    return path


def load_semantic(name: str) -> tuple[SemanticCorpus, np.ndarray, np.ndarray]:
    corpus = SemanticCorpus.from_dict(json.loads((WORK / f"{name}.json").read_text()))
    docs = np.load(WORK / "embeddings" / f"{name}_documents.npy")
    queries = np.load(WORK / "embeddings" / f"{name}_queries.npy")
    return corpus, docs, queries


def corpus_at(name: str, size: int | None, seed: int = 7) -> dict:
    """A corpus (or nested subset) as a plain dict: ids, texts, embeddings, queries, qrels."""
    if name == "fiqa":
        data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
        emb = np.load(ROOT / "data" / "embeddings" / "documents.npy")
        qemb = np.load(ROOT / "data" / "embeddings" / "queries.npy")
        if size and size < len(data.doc_ids):
            raise ValueError("FiQA is used at its full prepared size only")
        queries = [{"id": q, "text": t, "family": "fiqa"} for q, t in zip(data.query_ids, data.query_texts)]
        return {"name": "fiqa", "size": len(data.doc_ids), "doc_ids": data.doc_ids,
                "doc_texts": data.doc_texts, "embeddings": emb, "queries": queries,
                "query_embeddings": qemb, "qrels": data.qrels}
    corpus, emb, qemb = load_semantic(name)
    qindex = {q["id"]: i for i, q in enumerate(corpus.queries)}
    sub = corpus.subset(size, seed) if size else corpus
    rows = getattr(sub, "source_rows", list(range(len(corpus.doc_ids))))
    return {"name": name, "size": len(sub.doc_ids), "doc_ids": sub.doc_ids, "doc_texts": sub.doc_texts,
            "embeddings": emb[rows], "queries": sub.queries,
            "query_embeddings": qemb[[qindex[q["id"]] for q in sub.queries]], "qrels": sub.qrels()}


def write_subset(c: dict) -> tuple[Path, Path]:
    SUBSETS.mkdir(parents=True, exist_ok=True)
    stem = SUBSETS / f"{c['name']}_{c['size']}"
    stem.with_suffix(".json").write_text(json.dumps({"doc_ids": c["doc_ids"], "doc_texts": c["doc_texts"]}))
    np.save(stem.with_suffix(".npy"), c["embeddings"].astype(np.float32))
    return stem.with_suffix(".json"), stem.with_suffix(".npy")


def sample_queries(c: dict, n: int, seed: int = 11) -> list[int]:
    """Up to n query positions, stratified by family, fixed by the seed."""
    rng = random.Random(seed)
    by_family: dict[str, list[int]] = {}
    for i, q in enumerate(c["queries"]):
        by_family.setdefault(q.get("family", ""), []).append(i)
    for v in by_family.values():
        rng.shuffle(v)
    picked, families = [], sorted(by_family)
    while len(picked) < min(n, len(c["queries"])):
        for f in families:
            if by_family[f] and len(picked) < n:
                picked.append(by_family[f].pop())
    return sorted(picked)


@contextmanager
def provider(dataset: Path, embeddings: Path, version: str, pir: bool, record_bytes: int | None = None):
    cmd = [sys.executable, "-m", "ciphersearch.agent.provider", "--dataset", str(dataset),
           "--embeddings", str(embeddings), "--database-version", version]
    if pir:
        cmd.append("--pir")
    if record_bytes:
        cmd += ["--pir-record-bytes", str(record_bytes)]
    RAW.mkdir(parents=True, exist_ok=True)
    log = (RAW / "provider.log").open("a")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True)
    try:
        line = proc.stdout.readline()
        if not line.startswith("READY"):
            raise RuntimeError("provider failed to start; see results/v3/raw/provider.log")
        yield f"http://127.0.0.1:{line.split()[1]}", proc.pid
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log.close()


def string_values(obj) -> list[str]:
    """Every string inside a logged observation, decoded (no JSON escaping).

    Matching query text against json.dumps(obs) misses texts that contain characters JSON
    escapes, such as typographic quotes or double quotes (36 of 648 FiQA queries). The first
    exposure audit had that bug; see results/v3/raw/other_runs/README.md.
    """
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in string_values(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in string_values(v)]
    return []


def observed_any(obs: dict, texts) -> bool:
    values = string_values(obs)
    return any(t in v for t in texts for v in values)


def rss_mb(pid: int) -> float:
    import psutil
    try:
        return psutil.Process(pid).memory_info().rss / 2**20
    except psutil.Error:
        return float("nan")
