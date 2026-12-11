"""BEIR FiQA-2018: download, and a deterministic, documented subset.

The subset keeps the FULL official test split of queries and every document judged
relevant to any of them, then adds random distractors. Fewer distractors make retrieval
easier, so scores on a subset are NOT comparable to published BEIR numbers.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CORPUS_REPO, QRELS_REPO = "BeIR/fiqa", "BeIR/fiqa-qrels"
# Pinned so that everyone gets byte-identical data.
CORPUS_REVISION = "979c07a7cb5ccc6ca009792241fa1250b98055dd"
QRELS_REVISION = "252958f2d646e22cab6d0c72dd3f0d5de6d0655a"


@dataclass
class RetrievalDataset:
    doc_ids: list[str]
    doc_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, int]]  # query id -> {document id: relevance}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__))

    @classmethod
    def load(cls, path: Path) -> "RetrievalDataset":
        return cls(**json.loads(Path(path).read_text()))


def download_fiqa(cache_dir: Path):
    """Return (corpus {id: text}, queries {id: text}, test qrels)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def get(repo, name, revision):
        return hf_hub_download(repo, name, repo_type="dataset", revision=revision, cache_dir=cache_dir)

    def table(name):
        rows = pq.read_table(get(CORPUS_REPO, name, CORPUS_REVISION)).to_pylist()
        return {r["_id"]: f"{r.get('title') or ''} {r['text']}".strip() for r in rows}

    corpus = table("corpus/corpus-00000-of-00001.parquet")
    queries = table("queries/queries-00000-of-00001.parquet")
    qrels: dict[str, dict[str, int]] = {}
    with open(get(QRELS_REPO, "test.tsv", QRELS_REVISION)) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return corpus, queries, qrels


def build_subset(corpus: dict, queries: dict, qrels: dict, num_docs: int, seed: int,
                 num_queries: int | None = None) -> RetrievalDataset:
    """Deterministic subset: chosen queries + all their relevant docs + seeded distractors."""
    rng = np.random.default_rng(seed)
    query_ids = sorted(qrels, key=int)
    if num_queries is not None and num_queries < len(query_ids):
        chosen = rng.choice(len(query_ids), num_queries, replace=False)
        query_ids = [query_ids[i] for i in sorted(chosen)]
    qrels = {q: {d: r for d, r in qrels[q].items() if corpus.get(d)} for q in query_ids}
    query_ids = [q for q in query_ids if qrels[q]]

    relevant = {d for q in query_ids for d in qrels[q]}
    if len(relevant) > num_docs:
        raise ValueError(f"{len(relevant)} relevant documents do not fit in {num_docs}")
    # Documents with empty text cannot be embedded, so they are never sampled.
    pool = sorted((d for d in corpus if d not in relevant and corpus[d]), key=int)
    distractors = rng.choice(len(pool), min(num_docs - len(relevant), len(pool)), replace=False)
    doc_ids = sorted(relevant | {pool[i] for i in distractors}, key=int)
    return RetrievalDataset(doc_ids, [corpus[d] for d in doc_ids], query_ids,
                            [queries[q] for q in query_ids], {q: qrels[q] for q in query_ids})
