"""A MALICIOUS server's toolbox: real ciphertext-level tampering, for local experiments only.

Everything here uses only what the real server holds: public parameters, rotation keys,
public documents, and ciphertexts. No secret key, no decryption. That is the point: a
server can change encrypted scores homomorphically, without being able to read them,
because adding an encoded plaintext to a ciphertext adds it to the hidden values.

    promote:   ct <- ct + Encode(delta at the document's slot)     (Attack C, at ciphertext level)
    drop:      return one ciphertext fewer                          (Attack F)
    swap:      exchange two result ciphertexts                      (Attack D)
    replay:    return the ciphertexts computed for an earlier query (Attack H)
    database:  evaluate against modified document vectors           (Attack E)
"""

from __future__ import annotations

import numpy as np
import tenseal.sealapi as seal

from ..ckks_backend import Evaluation, from_bytes, to_bytes
from ..packing import calculate_batch_capacity, next_power_of_two


def score_location(method: str, doc: int, dimension: int, slots: int) -> tuple[int, int]:
    """(result ciphertext, slot) where document `doc`'s score lands."""
    if method == "naive":
        return doc, 0
    if method == "packed":
        per = calculate_batch_capacity(slots, dimension)
        return doc // per, (doc % per) * next_power_of_two(dimension)
    if method == "diagonal":
        return doc // slots, doc % slots
    raise ValueError(f"unknown method {method!r}")


def copy_ciphertext(ev: Evaluation, ct):
    return from_bytes(seal.Ciphertext, ev.context, to_bytes(ct))


def add_to_scores(ev: Evaluation, results: list, method: str, deltas: dict[int, float],
                  dimension: int) -> list:
    """Return copies of `results` whose hidden scores are shifted by `deltas` {doc: amount}."""
    out = [copy_ciphertext(ev, ct) for ct in results]
    by_ct: dict[int, np.ndarray] = {}
    for doc, amount in deltas.items():
        t, slot = score_location(method, doc, dimension, ev.slots)
        by_ct.setdefault(t, np.zeros(ev.slots))[slot] += amount
    for t, values in by_ct.items():
        ct = out[t]
        pt = seal.Plaintext()
        ev.encoder.encode(values.tolist(), ct.parms_id(), ct.scale, pt)  # match level and scale
        ev.evaluator.add_plain_inplace(ct, pt)
    return out


def drop_last(results: list) -> list:
    return list(results[:-1])


def swap(results: list, i: int, j: int) -> list:
    out = list(results)
    out[i], out[j] = out[j], out[i]
    return out


def modified_database(documents: np.ndarray, kind: str, rng: np.random.Generator,
                      scale: float = 1e-3) -> np.ndarray:
    """Documents a cheating server might search instead of the committed ones.

    replace-one:  one document's vector replaced by another document's vector
    perturb-all:  every vector nudged by noise of relative size `scale` (default 1e-3), then
                  re-normalized
                  (what a slightly different model revision might produce)
    shift:        document i's vector moved to position i+1 (an insertion near the start)
    """
    from ..plaintext import normalize_embeddings
    D = np.array(documents, dtype=np.float64, copy=True)
    if kind == "replace-one":
        i, j = rng.choice(len(D), 2, replace=False)
        D[i] = D[j]
    elif kind == "perturb-all":
        D = normalize_embeddings(D + scale * rng.normal(size=D.shape) / np.sqrt(D.shape[1]))
    elif kind == "shift":
        start = int(rng.integers(0, len(D) // 10))
        D[start + 1 :] = D[start:-1].copy()
    else:
        raise ValueError(f"unknown database modification {kind!r}")
    return D
