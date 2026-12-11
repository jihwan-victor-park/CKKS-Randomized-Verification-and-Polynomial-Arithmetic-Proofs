"""Embed the prepared dataset once, at full dimension, into data/embeddings/."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ciphersearch.datasets import RetrievalDataset
from ciphersearch.embeddings import MAX_TOKENS, MODEL, REVISION, Embedder

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
    out = ROOT / "data" / "embeddings"
    embedder = Embedder()
    t0 = time.time()
    queries = embedder.embed_queries(data.query_texts, args.batch_size, progress=True)
    documents = embedder.embed_documents(data.doc_texts, args.batch_size, progress=True)
    np.save(out / "queries.npy", queries)
    np.save(out / "documents.npy", documents)
    info = {"model": MODEL, "revision": REVISION, "runtime": "onnxruntime CPU (onnx/model.onnx, float32)",
            "max_tokens": MAX_TOKENS, "documents": len(documents), "queries": len(queries),
            "seconds": round(time.time() - t0, 1)}
    (ROOT / "results" / "raw" / "embedding_manifest.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
