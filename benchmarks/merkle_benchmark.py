"""RQ5: cost of committing to the database and of membership proofs.

Data:
  * "fiqa":      the real 5,000-document FiQA subset with its nomic embeddings.
  * "synthetic": random float32 embeddings and random ASCII texts whose lengths are drawn
                 from the FiQA text-length distribution (so hashing cost is comparable).
                 Used for 100 / 1,000 / 5,000 / 10,000 documents. Labeled in every row.

Timings: single process, time.perf_counter_ns. Per-proof times are medians over
`PROOFS` random indices; builds are repeated `REPS` times (first discarded as warm-up).
"""

from __future__ import annotations

import json
import time

import numpy as np
from common import ROOT, Recorder

from ciphersearch.commitments import (AuthenticatedDatabase, DocumentRecord, MerkleTree, hash_leaf,
                                      verify_membership, verify_record)
from ciphersearch.datasets import RetrievalDataset
from ciphersearch.embeddings import MODEL, REVISION

SIZES, REPS, PROOFS = (100, 1000, 5000, 10_000), 6, 1000
SCHEMA = """experiment_id timestamp dataset document_count repetition record_hash_ms tree_build_ms
total_commit_ms root_hex root_stable proof_gen_us_median proof_verify_us_median
record_verify_us_median siblings_min siblings_mean siblings_max sibling_bytes_max
encoded_proof_bytes_max tree_stored_hashes tree_storage_bytes status""".split()


def load_fiqa():
    data = RetrievalDataset.load(ROOT / "data" / "processed" / "fiqa.json")
    emb = np.load(ROOT / "data" / "embeddings" / "documents.npy")
    return data.doc_ids, data.doc_texts, emb


def synthetic_corpus(n, text_lengths, rng):
    lengths = rng.choice(text_lengths, n)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz     ", dtype=np.uint8)
    texts = [alphabet[rng.integers(0, len(alphabet), k)].tobytes().decode() for k in lengths]
    return [str(i) for i in range(n)], texts, rng.normal(size=(n, 768)).astype(np.float32)


def measure(rec, dataset, ids, texts, emb, rng):
    n, roots = len(ids), set()
    for rep in range(REPS):
        t0 = time.perf_counter_ns()
        records = [DocumentRecord.from_content("bench-v1", i, d, t, e, MODEL, REVISION)
                   for i, (d, t, e) in enumerate(zip(ids, texts, emb))]
        t1 = time.perf_counter_ns()
        tree = MerkleTree([hash_leaf(r.encode()) for r in records])
        t2 = time.perf_counter_ns()
        roots.add(tree.root)
        if rep == 0:
            continue  # warm-up
        manifest = AuthenticatedDatabase(records, tree).manifest(dataset, "bench")
        picks = rng.integers(0, n, PROOFS)
        gen, ver, full, sizes, enc = [], [], [], [], []
        for i in picks:
            s = time.perf_counter_ns()
            proof = tree.prove(int(i))
            gen.append(time.perf_counter_ns() - s)
            leaf = hash_leaf(records[i].encode())
            s = time.perf_counter_ns()
            ok = verify_membership(leaf, proof, int(i), n, tree.root)
            ver.append(time.perf_counter_ns() - s)
            s = time.perf_counter_ns()
            ok2, _ = verify_record(manifest, int(i), records[i], proof, texts[i], emb[i])
            full.append(time.perf_counter_ns() - s)
            assert ok and ok2
            sizes.append(len(proof.siblings))
            enc.append(len(proof.encode()))
        rec.add(dataset=dataset, document_count=n, repetition=rep,
                record_hash_ms=(t1 - t0) / 1e6, tree_build_ms=(t2 - t1) / 1e6,
                total_commit_ms=(t2 - t0) / 1e6, root_hex=tree.root.hex(),
                root_stable=len(roots) == 1,
                proof_gen_us_median=np.median(gen) / 1e3, proof_verify_us_median=np.median(ver) / 1e3,
                record_verify_us_median=np.median(full) / 1e3, siblings_min=min(sizes),
                siblings_mean=float(np.mean(sizes)), siblings_max=max(sizes),
                sibling_bytes_max=32 * max(sizes), encoded_proof_bytes_max=max(enc),
                tree_stored_hashes=tree.stored_hashes(), tree_storage_bytes=32 * tree.stored_hashes())
    print(f"  {dataset:9s} M={n:>6}: build {(t2 - t0) / 1e6:7.1f} ms, proof {max(sizes)} hashes, "
          f"verify {np.median(ver) / 1e3:.1f} us, root stable: {len(roots) == 1}", flush=True)


def main() -> None:
    cfg = {"output": "results/verification"}
    rec = Recorder(cfg, "merkle", SCHEMA)
    rng = np.random.default_rng(4410)  # SIMULATION seed: picks proof indices and synthetic data
    ids, texts, emb = load_fiqa()
    lengths = np.array([len(t.encode()) for t in texts])
    print(f"FiQA text length: mean {lengths.mean():.0f} bytes, median {np.median(lengths):.0f}")
    measure(rec, "fiqa", ids, texts, emb, rng)
    for n in SIZES:
        measure(rec, "synthetic", *synthetic_corpus(n, lengths, rng), rng)
    rec.save()
    (rec.raw / "merkle_text_lengths.json").write_text(json.dumps(
        {"mean_bytes": float(lengths.mean()), "median_bytes": float(np.median(lengths))}))


if __name__ == "__main__":
    main()
