"""E2 + E3: architectures A-D on the same queries, plus the exposure audit.

For each corpus (synthetic email at 100 / 1,000 / 10,000 records; FiQA at 5,000) a separate
provider PROCESS is started on loopback. Per query, in random order:

    A@d   conventional: task text -> provider (embeds, searches, returns top-5 texts + proofs)
    B@d   local: embed + exact NumPy search on the device
    C     CKKS diagonal search, d=256, secret audit (4 challenges), top-5 fetched by index
    D     as C, but the top-5 records are fetched with PIR

Loopback has no network delay: latency here is compute + serialization. Network time is
modelled later from the byte counts. Email under A means the user's mail sits at the
provider: it is measured as the status-quo baseline, and the policy forbids it.

    python benchmarks/v3_architectures.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time

import numpy as np

from v3_common import observed_any, RAW, RUNTIME, corpus_at, provider, rss_mb, sample_queries, write_csv, write_subset
from ciphersearch.agent.backends import (LocalRetriever, ProviderClient, QueryEmbedder,
                                         build_trusted_state, default_tolerances, run_local)
from ciphersearch.metrics import ndcg_at_k, recall_at_k, topk_agreement
from common import ROOT

K, FETCH, CKKS_D, METHOD = 10, 5, 256, "diagonal"
CONFIGS = [("email", 100, 10), ("email", 1000, 30), ("email", 10_000, 30), ("fiqa", None, 30)]
FIQA_RECORD_BYTES = 12_288  # one BFV ciphertext of 4,096 slots x 3 bytes; fits every FiQA payload
WARMUP = 2


def quality(c: dict, qi: int, ids: list[int]) -> dict:
    rel = c["qrels"][c["queries"][qi]["id"]]
    ranked = [c["doc_ids"][i] for i in ids]
    return {"ndcg10": ndcg_at_k(ranked, rel, K), "recall10": recall_at_k(ranked, set(rel), K)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", help="run one corpus name only (e.g. fiqa)")
    parser.add_argument("--archs", default="ABCD", help="subset of A,B,C,D to run")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    configs = [("email", 100, 3), ("email", 1000, 3)] if args.quick else CONFIGS
    if args.only:
        configs = [c for c in configs if c[0] == args.only]
    rng = random.Random(4410)
    embedder = QueryEmbedder()
    embedder("warm up")
    tolerances = default_tolerances(ROOT)
    rows, one_time, exposure = [], [], []

    for name, size, nq in configs:
        c = corpus_at(name, size)
        dataset, emb_path = write_subset(c)
        version = f"{name}-{c['size']}-v3"
        picks = sample_queries(c, nq + WARMUP)
        trusted_dir = RUNTIME / f"{name}_{c['size']}"
        if trusted_dir.exists():  # this script's own state: start every run from fresh challenges
            shutil.rmtree(trusted_dir)
        # C and D each audit every query with 4 challenges; rejections re-key but use no extra
        state, tinfo = build_trusted_state(trusted_dir, c["doc_ids"], c["doc_texts"],
                                           c["embeddings"], version, f"v3 {name}", (CKKS_D,),
                                           challenges=8 * len(picks) + 80)
        record_bytes = FIQA_RECORD_BYTES if name == "fiqa" else None
        use_pir = "D" in args.archs
        with provider(dataset, emb_path, version, pir=use_pir, record_bytes=record_bytes) as (url, pid):
            pc = ProviderClient(url)
            local = LocalRetriever(c["embeddings"], c["doc_texts"])
            prep = {d: local.prepare(d) for d in (256, 768)}
            t0 = time.perf_counter()
            ckks = pc.ckks_client(state, tolerances, CKKS_D, METHOD)
            ckks_setup_ms = (time.perf_counter() - t0) * 1e3
            pir_setup = pc.open_pir() if use_pir else {"setup_ms": None, "galois_key_bytes": None, "layout": None}
            _, bulk = pc.bulk_download(state.manifest)
            one_time.append({
                "corpus": name, "size": c["size"], "trusted_commit_ms": tinfo["commit_ms"],
                "trusted_challenge_s": tinfo["challenge_s"][CKKS_D], "challenges": tinfo["challenges"],
                "challenge_state_bytes": tinfo["challenges"] * (32 + 8 * CKKS_D),
                "ckks_session_ms": ckks_setup_ms, "ckks_keygen_ms": ckks.client.keygen_ms,
                "ckks_eval_key_bytes": ckks.client.evaluation_key_bytes,
                "pir_session_ms": pir_setup["setup_ms"], "pir_galois_key_bytes": pir_setup["galois_key_bytes"],
                "pir_layout": pir_setup["layout"], "bulk_download_bytes": bulk["download_bytes"],
                "bulk_download_ms": bulk["download_ms"], "bulk_verify_ms": bulk["verify_ms"],
                "local_prepare_ms": prep, "local_index_bytes_768": local.index_bytes(768),
                "embeddings_float32_bytes": int(c["embeddings"].nbytes),
                "provider_rss_mb": rss_mb(pid)})
            print(f"[v3] {name} M={c['size']}: setup done, provider RSS {rss_mb(pid):.0f} MB", flush=True)

            for n, qi in enumerate(picks):
                text = c["queries"][qi]["text"]
                plans = [p for p in [("A", 256), ("A", 768), ("B", 256), ("B", 768), ("C", CKKS_D), ("D", CKKS_D)]
                         if p[0] in args.archs]
                rng.shuffle(plans)
                results = {}
                for arch, d in plans:
                    if arch == "A":
                        r = pc.plain_search(text, K, d, FETCH, state.manifest)
                    elif arch == "B":
                        r = run_local(embedder, local, text, K, d, FETCH)
                    else:
                        r = pc.run_ckks(ckks, embedder, text, K, METHOD, FETCH, pir=arch == "D")
                    results[arch, d] = r
                if n < WARMUP:
                    continue
                for (arch, d), r in results.items():
                    row = {"corpus": name, "size": c["size"], "query": c["queries"][qi]["id"],
                           "family": c["queries"][qi].get("family", ""), "arch": r.arch, "dimension": d,
                           "latency_ms": r.latency_ms, "client_cpu_ms": r.client_cpu_ms,
                           "server_cpu_ms": r.server_cpu_ms, "upload_bytes": r.upload_bytes,
                           "download_bytes": r.download_bytes, "records_requested": r.records_requested,
                           "records_verified": r.records_verified, "accepted": r.accepted}
                    if r.ids:
                        row.update(quality(c, qi, r.ids))
                        if ("B", d) in results:
                            row["agreement_vs_local"] = topk_agreement(r.ids, results["B", d].ids, K)
                        else:  # D-only pass: compare with exact plaintext ranking
                            exact = local.search(c["query_embeddings"][qi], K, d)[0]
                            row["agreement_vs_local"] = topk_agreement(r.ids, [int(i) for i in exact], K)
                    row.update({f"d_{k}": v for k, v in r.detail.items() if not isinstance(v, (list, dict))})
                    rows.append(row)
            obs = pc.observations()
            texts = [c["queries"][qi]["text"] for qi in picks]
            by_endpoint: dict[str, dict] = {}
            for o in obs:
                e = by_endpoint.setdefault(o["endpoint"], {"requests": 0, "saw_query_text": 0,
                                                            "saw_indices": 0})
                e["requests"] += 1
                e["saw_query_text"] += observed_any(o, texts)
                e["saw_indices"] += bool(o.get("indices") or o.get("result_ids"))
            exposure.append({"corpus": name, "size": c["size"], "queries": len(picks),
                             "endpoints": by_endpoint, "rekeys": ckks.rekeys})
            print(f"[v3] {name} M={c['size']}: {len(picks) - WARMUP} queries done", flush=True)

    suffix = ("_quick" if args.quick else "") + args.suffix
    write_csv(f"architectures{suffix}", rows, {"k": K, "fetch": FETCH, "ckks_dimension": CKKS_D,
                                               "method": METHOD, "warmup_discarded": WARMUP})
    (RAW / f"architectures_one_time{suffix}.json").write_text(json.dumps(one_time, indent=2, default=float))
    (RAW / f"exposure_audit{suffix}.json").write_text(json.dumps(exposure, indent=2))
    print(f"[v3] wrote {len(rows)} rows")


if __name__ == "__main__":
    np.random.seed(0)
    main()
