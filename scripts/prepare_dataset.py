"""Download FiQA and write a deterministic subset to data/processed/fiqa.json."""

import argparse
import json
from pathlib import Path

from ciphersearch.datasets import (CORPUS_REVISION, QRELS_REVISION, build_subset, download_fiqa)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=5000)
    parser.add_argument("--queries", type=int, default=None, help="default: all test queries")
    parser.add_argument("--seed", type=int, default=4410)
    args = parser.parse_args()

    corpus, queries, qrels = download_fiqa(ROOT / "data" / "raw")
    data = build_subset(corpus, queries, qrels, args.docs, args.seed, args.queries)
    data.save(ROOT / "data" / "processed" / "fiqa.json")

    relevant = {d for q in data.qrels.values() for d in q}
    manifest = {
        "dataset": "BEIR FiQA-2018, official test split", "license": "CC-BY-SA-4.0",
        "corpus_revision": CORPUS_REVISION, "qrels_revision": QRELS_REVISION,
        "full_corpus_size": len(corpus), "empty_documents_in_corpus": sum(not t for t in corpus.values()),
        "full_test_queries": len(qrels), "seed": args.seed,
        "subset_documents": len(data.doc_ids), "subset_queries": len(data.query_ids),
        "relevant_documents": len(relevant), "distractors": len(data.doc_ids) - len(relevant),
        "mean_relevant_per_query": sum(map(len, data.qrels.values())) / len(data.qrels),
        "query_ids": data.query_ids, "doc_ids": data.doc_ids,
    }
    out = ROOT / "results" / "raw" / "fiqa_subset_manifest.json"
    out.write_text(json.dumps(manifest))
    print(json.dumps({k: v for k, v in manifest.items() if not k.endswith("_ids")}, indent=2))


if __name__ == "__main__":
    main()
