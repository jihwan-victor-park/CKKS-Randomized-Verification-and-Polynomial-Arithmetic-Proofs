"""Generate the synthetic everyday-AI workloads and embed them locally.

    python scripts/make_workloads.py            # -> data/workloads/ (not committed)

Outputs: email.json, memory.json, calendar.json, finance.json, embeddings/*.npy and
manifest.json (seeds, sizes, SHA-256 of every file, embedding time). Generation is
deterministic; the manifest lets anyone check that they regenerated identical data.
Embedding runs on this machine (nomic-embed-text-v1.5, ONNX); no text leaves it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from ciphersearch.embeddings import MODEL, REVISION, Embedder
from ciphersearch.workloads import (generate_calendar, generate_emails, generate_memory,
                                    generate_transactions)

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "workloads"))
    parser.add_argument("--emails", type=int, default=10_000)
    parser.add_argument("--notes", type=int, default=2_000)
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "embeddings").mkdir(parents=True, exist_ok=True)

    corpora = {"email": generate_emails(args.emails), "memory": generate_memory(args.notes)}
    for name, corpus in corpora.items():
        (out / f"{name}.json").write_text(json.dumps(corpus.to_dict()))
    (out / "calendar.json").write_text(json.dumps(generate_calendar()))
    (out / "finance.json").write_text(json.dumps(generate_transactions()))

    timings = {}
    if not args.skip_embeddings:
        embedder = Embedder()
        for name, corpus in corpora.items():
            t0 = time.perf_counter()
            docs = embedder.embed_documents(corpus.doc_texts, batch_size=32, progress=True)
            t1 = time.perf_counter()
            queries = embedder.embed_queries([q["text"] for q in corpus.queries], batch_size=32)
            t2 = time.perf_counter()
            np.save(out / "embeddings" / f"{name}_documents.npy", docs.astype(np.float32))
            np.save(out / "embeddings" / f"{name}_queries.npy", queries.astype(np.float32))
            timings[name] = {"documents": len(docs), "document_seconds": round(t1 - t0, 2),
                             "queries": len(queries), "query_seconds": round(t2 - t1, 2)}
            print(f"{name}: {len(docs)} documents in {t1 - t0:.1f} s", flush=True)

    manifest = {
        "generator": "ciphersearch.workloads.synthetic", "seeds": {"email": 4410, "memory": 4411,
                                                                  "calendar": 4412, "finance": 4413},
        "sizes": {"email": args.emails, "memory": args.notes},
        "queries": {n: len(c.queries) for n, c in corpora.items()},
        "embedding_model": MODEL, "embedding_revision": REVISION, "embedding_timings": timings,
        "python": platform.python_version(),
        "sha256": {p.relative_to(out).as_posix(): sha256_file(p)
                   for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("sizes", "queries", "embedding_timings")}, indent=2))


if __name__ == "__main__":
    main()
