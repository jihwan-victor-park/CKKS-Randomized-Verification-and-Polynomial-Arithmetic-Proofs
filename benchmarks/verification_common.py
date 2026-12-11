"""Shared helpers for the RQ5-RQ7 experiments (results under results/verification/)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from common import ROOT, environment

from ciphersearch.commitments import derive_dimension
from ciphersearch.verification import ToleranceModel

RAW = ROOT / "results" / "verification" / "raw"
CONFIGS = [("diagonal", 256, 5000), ("packed", 256, 5000), ("naive", 256, 1000), ("diagonal", 768, 5000)]
AUDIT_CONFIG = ROOT / "configs" / "audit.json"


def label(method, d, M):
    return f"{method}-d{d}-M{M}"


def load_honest(method, d, M):
    """(D, queries Q (n x d), honest errors eta (n x M), split labels, keyset ids)."""
    z = np.load(RAW / f"honest_{method}_d{d}_M{M}.npz")
    docs = np.load(ROOT / "data" / "embeddings" / "documents.npy")[:M]
    queries = np.load(ROOT / "data" / "embeddings" / "queries.npy")
    D = derive_dimension(docs, d)
    Q = derive_dimension(queries[z["query_index"]], d)
    return D, Q, z["errors"].astype(np.float64), z["split"], z["keyset"]


def tolerances() -> dict[str, ToleranceModel]:
    cfg = json.loads(AUDIT_CONFIG.read_text())
    return {m: ToleranceModel(v["error_rms"], cfg["delta"]) for m, v in cfg["methods"].items()}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def write_csv(name: str, rows: list[dict]) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RAW / f"{name}.env.json").write_text(json.dumps(environment(), indent=2))
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)
    return path
