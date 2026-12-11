"""Shared benchmark machinery: environment capture, timing policy, CSV output.

Timing policy
  * time.perf_counter_ns, SEAL is single-threaded, BLAS is pinned to one thread.
  * Document encoding is an OFFLINE cost and is excluded from server time.
  * Methods are interleaved in random order within each repetition, so slow drift
    (thermal, background load) hits all of them alike.
  * The first repetition is a warm-up and is discarded.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import tenseal  # noqa: E402

from ciphersearch.ckks_backend import Evaluation, OpStats, to_bytes  # noqa: E402
from ciphersearch.client import ClientCrypto  # noqa: E402
from ciphersearch.config import load_config  # noqa: E402
from ciphersearch.methods import METHODS  # noqa: E402
from ciphersearch.metrics import error_metrics, topk_agreement  # noqa: E402
from ciphersearch.packing import next_power_of_two  # noqa: E402
from ciphersearch.plaintext import normalize_embeddings, top_k  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1000  # plaintext batches held in memory at once

COLUMNS = """experiment_id timestamp method backend backend_version dataset query_id random_seed
repetition document_count original_dimension padded_dimension ring_dimension slot_capacity
documents_per_batch batch_count multiplication_count rotation_count addition_count rescale_count
keygen_ms embedding_ms encryption_ms server_eval_ms multiply_ms rescale_ms rotate_ms add_ms
decryption_ms topk_ms serialization_ms end_to_end_ms documents_per_second query_ciphertext_bytes
result_ciphertext_count result_ciphertext_bytes evaluation_key_bytes memory_rss_mb mae rmse
max_error topk_agreement recall_at_10 ndcg_at_10 modulus_bits status""".split()


def parse_config() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "full_benchmark.yaml"))
    return load_config(parser.parse_args().config)


def environment() -> dict:
    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return "NA"
    vm = psutil.virtual_memory()
    return {
        "captured": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"), "model": sh("sysctl", "-n", "hw.model"),
        "cores": os.cpu_count(), "ram_gb": round(vm.total / 2**30, 1),
        "ram_available_gb": round(vm.available / 2**30, 1),
        "os": f"macOS {platform.mac_ver()[0]}", "arch": platform.machine(),
        "python": platform.python_version(), "numpy": np.__version__, "tenseal": tenseal.__version__,
        "power": sh("pmset", "-g", "batt").splitlines()[:2], "load_average": os.getloadavg(),
    }


class Recorder:
    """Collects rows and writes results/raw/<name>.csv plus the environment."""

    def __init__(self, cfg: dict, name: str, schema: list[str] = COLUMNS) -> None:
        self.cfg, self.name, self.schema, self.rows = cfg, name, schema, []
        base = ROOT / cfg.get("output", "results")
        self.raw = base / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.start_env = environment()

    def add(self, **row) -> None:
        unknown = set(row) - set(self.schema)
        assert not unknown, f"columns missing from the schema: {unknown}"
        defaults = {"experiment_id": self.name, "backend": "SEAL via TenSEAL",
                    "backend_version": tenseal.__version__, "status": "ok",
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        full = {**{k: v for k, v in defaults.items() if k in self.schema}, **row}
        self.rows.append({c: full.get(c, "NA") for c in self.schema})

    def save(self) -> None:
        with open(self.raw / f"{self.name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, self.schema)
            writer.writeheader()
            writer.writerows(self.rows)
        (self.raw / f"{self.name}.env.json").write_text(
            json.dumps({"start": self.start_env, "end": environment()}, indent=2))
        print(f"[{self.name}] wrote {len(self.rows)} rows", flush=True)


class Setup:
    """One method on one document set: keys, index, and a measured query."""

    def __init__(self, crypto: ClientCrypto, method: str, documents: np.ndarray) -> None:
        self.crypto, self.method, self.documents = crypto, method, documents
        self.num_docs, self.dimension = documents.shape
        slots = crypto.params.slots
        steps = METHODS[method].rotation_steps(self.dimension, slots)
        t0 = time.perf_counter_ns()
        keys = crypto.galois_keys(steps)
        self.keygen_ms = (time.perf_counter_ns() - t0) / 1e6
        self.key_bytes = len(crypto.galois_keys_bytes(steps))
        self.ev = Evaluation(crypto.params, keys)
        self.index = METHODS[method].index(self.ev, documents)
        self.chunked = method != "diagonal" and self.index.num_batches > CHUNK
        if not self.chunked:
            self.index.precompute()

    def _results(self, query_ct):
        if not self.chunked:
            yield from self.index.evaluate(query_ct)
            return
        for start in range(0, self.index.num_batches, CHUNK):
            chunk = range(start, min(start + CHUNK, self.index.num_batches))
            self._offline_ns -= time.perf_counter_ns()
            self.index.precompute(chunk)
            self._offline_ns += time.perf_counter_ns()
            yield from self.index.evaluate(query_ct, chunk)

    def run(self, query: np.ndarray, k: int = 10) -> tuple[dict, np.ndarray]:
        """One full query. Returns (measurements, decrypted scores)."""
        clock, crypto, slots = time.perf_counter_ns, self.crypto, self.crypto.params.slots
        t0 = clock()
        query_ct = crypto.encrypt_query(query)
        encrypt_ns = clock() - t0

        self.ev.stats, self._offline_ns = OpStats(), 0
        server_ns = decrypt_ns = 0
        n_results, result_bytes, decrypted = 0, 0, []
        results = self._results(query_ct)
        while True:
            t0 = clock()
            ct = next(results, None)
            server_ns += clock() - t0
            if ct is None:
                break
            if n_results == 0:  # every result ciphertext has the same shape
                first_bytes = len(to_bytes(ct))
            n_results += 1
            t0 = clock()
            decrypted.append(self._compact(crypto.decrypt(ct)))
            decrypt_ns += clock() - t0
        server_ns -= self._offline_ns
        result_bytes = first_bytes * n_results

        t0 = clock()
        scores = METHODS[self.method].extract(iter(decrypted), self.num_docs, self.dimension, slots)
        decrypt_ns += clock() - t0
        t0 = clock()
        ranked, _ = top_k(scores, min(k, self.num_docs))
        topk_ns = clock() - t0

        reference = self.documents @ query
        ref_ranked, _ = top_k(reference, min(k, self.num_docs))
        count, ms = self.ev.stats.count, {o: n / 1e6 for o, n in self.ev.stats.ns.items()}
        total_ms = (encrypt_ns + server_ns + decrypt_ns + topk_ns) / 1e6
        return {
            "method": self.method, "document_count": self.num_docs,
            "original_dimension": self.dimension,
            "padded_dimension": next_power_of_two(self.dimension),
            "ring_dimension": crypto.params.ring_dimension, "slot_capacity": slots,
            "modulus_bits": "-".join(map(str, crypto.params.modulus_bits)),
            "documents_per_batch": getattr(self.index, "docs_per_batch", slots),
            "batch_count": self.index.num_batches,
            "multiplication_count": count["multiply_plain"], "rotation_count": count["rotate"],
            "addition_count": count["add"], "rescale_count": count["rescale"],
            "keygen_ms": self.keygen_ms, "encryption_ms": encrypt_ns / 1e6,
            "server_eval_ms": server_ns / 1e6, "multiply_ms": ms.get("multiply_plain", 0),
            "rescale_ms": ms.get("rescale", 0), "rotate_ms": ms.get("rotate", 0),
            "add_ms": ms.get("add", 0), "decryption_ms": decrypt_ns / 1e6,
            "topk_ms": topk_ns / 1e6, "end_to_end_ms": total_ms,
            "documents_per_second": self.num_docs / (server_ns / 1e9),
            "query_ciphertext_bytes": len(crypto.encrypt_query_bytes(query)),
            "result_ciphertext_count": n_results, "result_ciphertext_bytes": result_bytes,
            "evaluation_key_bytes": self.key_bytes,
            "memory_rss_mb": psutil.Process().memory_info().rss / 2**20,
            "topk_agreement": topk_agreement(ranked, ref_ranked, min(k, self.num_docs)),
            **error_metrics(reference, scores),
        }, scores

    def _compact(self, slots: np.ndarray) -> np.ndarray:
        """Naive search returns one score per 4096-slot result; keep only what is read."""
        return slots[: next_power_of_two(self.dimension)].copy() if self.method == "naive" else slots


def plaintext_row(query: np.ndarray, documents: np.ndarray, inner: int = 50) -> dict:
    """Single-threaded NumPy baseline; `inner` calls averaged because one is microseconds."""
    t0 = time.perf_counter_ns()
    for _ in range(inner):
        scores = documents @ query
    ms = (time.perf_counter_ns() - t0) / inner / 1e6
    t0 = time.perf_counter_ns()
    top_k(scores, 10)
    topk = (time.perf_counter_ns() - t0) / 1e6
    return {"method": "plaintext", "document_count": len(documents),
            "original_dimension": documents.shape[1], "server_eval_ms": ms, "topk_ms": topk,
            "end_to_end_ms": ms + topk, "documents_per_second": len(documents) / (ms / 1e3)}


def synthetic(num_docs: int, dimension: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(query, documents): random unit vectors. No semantic meaning whatsoever."""
    rng = np.random.default_rng(seed)
    return (normalize_embeddings(rng.normal(size=dimension)),
            normalize_embeddings(rng.normal(size=(num_docs, dimension))))
