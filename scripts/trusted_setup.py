"""Trusted offline preprocessing for authenticated, audited search.

    python scripts/trusted_setup.py                     # FiQA, 5,000 documents
    python scripts/trusted_setup.py --synthetic         # 500 random documents, no download

Run this where the TRUE database is available (here: the locally prepared FiQA subset).
It writes, to runtime/trusted/ (ignored by Git, mode 0700):
    manifest.json, pinned_digest.txt    the database commitment the client will trust
    pool_d<d>/                          secret audit challenges (seeds + w = r^T D)

The pinned digest is printed: compare it out of band if the manifest comes from elsewhere.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ciphersearch.commitments import AuthenticatedDatabase
from ciphersearch.embeddings import MODEL, REVISION
from ciphersearch.security.authenticated_search import trusted_setup

ROOT = Path(__file__).resolve().parents[1]
DATABASE_VERSION = "fiqa-5000-v1"


def synthetic_corpus(n: int = 500):
    """Matches run_demo.py --synthetic: same seed, embeddings stored as float32."""
    rng = np.random.default_rng(0)
    docs = rng.normal(size=(n, 256)).astype(np.float32)
    return [str(i) for i in range(n)], [f"synthetic document {i}" for i in range(n)], docs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--dims", type=int, nargs="+", default=[256])
    parser.add_argument("--challenges", type=int, default=1000, help="per dimension (4 per query)")
    parser.add_argument("--out", default=str(ROOT / "runtime" / "trusted"))
    args = parser.parse_args()

    if args.synthetic:
        ids, texts, emb = synthetic_corpus()
        dataset, version, model, revision = "synthetic", "seed0-500", "synthetic", "none"
        dims = [d for d in args.dims if d <= 256] or [256]
        supported = (256, 128, 64)
    else:
        from ciphersearch.datasets import RetrievalDataset
        data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
        ids, texts = data.doc_ids, data.doc_texts
        emb = np.load(ROOT / "data" / "embeddings" / "documents.npy")
        subset = json.loads((ROOT / "results" / "raw" / "fiqa_subset_manifest.json").read_text())
        dataset = "BEIR FiQA-2018 test subset"
        version = f"corpus@{subset['corpus_revision'][:12]} seed={subset['seed']} docs={subset['subset_documents']}"
        model, revision, dims, supported = MODEL, REVISION, args.dims, (768, 512, 256, 128, 64)

    t0 = time.perf_counter()
    db = AuthenticatedDatabase.build(ids, texts, emb, DATABASE_VERSION, model, revision)
    manifest = db.manifest(dataset, version, supported)
    t1 = time.perf_counter()
    timings = trusted_setup(Path(args.out), manifest, emb, dims, args.challenges)
    print(f"Committed {manifest.num_documents} documents in {(t1 - t0) * 1e3:.0f} ms "
          f"(Merkle root {manifest.merkle_root[:16]}...)")
    for d, s in timings.items():
        print(f"Prepared {args.challenges} secret challenges for d={d} in {s:.2f} s "
              f"({args.challenges * (32 + 8 * d) / 1024:.0f} KB of client state)")
    print(f"Pinned manifest digest: {manifest.digest().hex()}")
    print(f"Written to {args.out} (keep private; never commit)")


if __name__ == "__main__":
    main()
