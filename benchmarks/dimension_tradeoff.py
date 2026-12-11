"""Experiment 4 (RQ3, RQ4): what does a shorter Matryoshka embedding cost and buy?

Part A  plaintext quality on EVERY test query: pure semantic loss, no cryptography.
Part B  encrypted search on a sample of queries: CKKS error, agreement, latency.
Keeping the parts separate is what lets us attribute quality loss to the right cause.
"""

import numpy as np

from common import (ClientCrypto, ROOT, Recorder, Setup, parse_config, top_k)
from ciphersearch.datasets import RetrievalDataset
from ciphersearch.embeddings import load_embeddings, truncate
from ciphersearch.metrics import mrr_at_k, ndcg_at_k, recall_at_k

QUALITY = ["experiment_id", "dataset", "query_id", "original_dimension", "document_count",
           "recall_at_10", "ndcg_at_10", "mrr_at_10", "topk_agreement_vs_768"]


def main() -> None:
    cfg = parse_config()
    c, k = cfg["tradeoff"], cfg["tradeoff"]["k"]
    data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
    doc_full, query_full = load_embeddings(ROOT / "data" / "embeddings")
    assert len(doc_full) == len(data.doc_ids) and len(query_full) == len(data.query_ids)

    quality = Recorder(cfg, "retrieval_quality", QUALITY)
    full_top: dict[str, list] = {}
    for dim in c["dimensions"]:  # 768 must come first
        docs, queries = truncate(doc_full, dim), truncate(query_full, dim)
        for qid, q in zip(data.query_ids, queries):
            ranked = [data.doc_ids[i] for i in top_k(docs @ q, k)[0]]
            full_top.setdefault(qid, ranked)
            rel = data.qrels[qid]
            quality.add(dataset="fiqa-subset", query_id=qid, original_dimension=dim,
                        document_count=len(docs), recall_at_10=recall_at_k(ranked, set(rel), k),
                        ndcg_at_10=ndcg_at_k(ranked, rel, k), mrr_at_10=mrr_at_k(ranked, set(rel), k),
                        topk_agreement_vs_768=len(set(ranked) & set(full_top[qid])) / k)
    quality.save()

    rec = Recorder(cfg, "dimension_tradeoff")
    rng = np.random.default_rng(cfg["seed"])
    sample = sorted(rng.choice(len(data.query_ids), c["encrypted_queries"], replace=False))
    crypto = ClientCrypto(cfg["ckks"])
    for dim in c["dimensions"]:
        docs, queries = truncate(doc_full, dim), truncate(query_full, dim)
        setups = {m: Setup(crypto, m, docs) for m in ("packed", "diagonal")}
        for m in setups:
            setups[m].run(queries[sample[0]])  # warm-up
        for i in sample:
            qid, rel = data.query_ids[i], data.qrels[data.query_ids[i]]
            for method in rng.permutation(list(setups)):
                row, scores = setups[method].run(queries[i], k)
                ranked = [data.doc_ids[j] for j in top_k(scores, k)[0]]
                rec.add(dataset="fiqa-subset", query_id=qid, recall_at_10=recall_at_k(ranked, set(rel), k),
                        ndcg_at_10=ndcg_at_k(ranked, rel, k), **row)
        print(f"[dimension_tradeoff] d={dim} done", flush=True)
    rec.save()


if __name__ == "__main__":
    main()
