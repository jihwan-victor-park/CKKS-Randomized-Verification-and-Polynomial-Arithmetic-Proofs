"""Freivalds-style randomized check of decrypted search scores (client side only).

The server claims y = D q. For a secret random r and the precomputed w = r^T D,

    r^T y  =  r^T (D q)  =  (r^T D) q  =  w . q          (associativity)

so the client checks one number instead of recomputing all M scores:
    online:  O(M + d)   (regenerate r, two dot products)
    offline: O(M d) per challenge (computing w needs the trusted D)

This is NOT a SNARK, not zero knowledge, and not publicly verifiable: it works only for
the holder of the secret challenge, and its guarantee is conditional on the error model
in `tolerance.py`. Structural checks run first, because a short or malformed response
must be rejected outright, not "probably".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .challenge_pool import AuditBinding, ChallengePool, ChallengeRecord
from .tolerance import ToleranceModel

SCORE_BOUND = 1.001  # unit vectors: |cosine| <= 1, plus room for CKKS error


class MalformedResponse(ValueError):
    """Rejected by structure, before any probabilistic check."""


def validate_scores(scores, expected_count: int) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise MalformedResponse(f"expected a vector of scores, got shape {scores.shape}")
    if len(scores) != expected_count:
        raise MalformedResponse(f"expected {expected_count} scores, got {len(scores)}")
    if not np.issubdtype(scores.dtype, np.floating) or not np.all(np.isfinite(scores)):
        raise MalformedResponse("scores must be finite real numbers")
    if np.max(np.abs(scores)) > SCORE_BOUND:
        raise MalformedResponse("a score lies outside [-1, 1]: impossible for unit vectors")
    return scores.astype(np.float64)


def calculate_verification_residual(challenge: np.ndarray, w: np.ndarray, query: np.ndarray,
                                    scores: np.ndarray) -> float:
    """r^T y - w . q. Zero for exact honest arithmetic; stays on the client."""
    return float(challenge @ scores - w @ query)


@dataclass(frozen=True)
class AuditResult:
    accepted: bool
    challenges_used: int
    threshold: float
    # Private to the client: never send, log, or act on these in a way the server sees.
    residuals: tuple[float, ...] = field(repr=False)
    reason: str = ""


def verify_result(query: np.ndarray, scores: np.ndarray, record: ChallengeRecord,
                  threshold: float) -> tuple[bool, float]:
    r = record.challenge(len(scores))
    residual = calculate_verification_residual(r, record.w, query, scores)
    return abs(residual) <= threshold, residual


def verify_multiple_challenges(query: np.ndarray, scores: np.ndarray,
                               records: list[ChallengeRecord], threshold: float) -> AuditResult:
    """Accept only if every challenge passes. All are evaluated (no early exit), so the
    running time does not depend on which challenge failed."""
    outcomes = [verify_result(query, scores, rec, threshold) for rec in records]
    ok = all(o for o, _ in outcomes)
    return AuditResult(ok, len(records), threshold, tuple(r for _, r in outcomes),
                       "ok" if ok else "randomized check failed")


class Auditor:
    """Client-side auditor bound to one trusted manifest, dimension and database size."""

    def __init__(self, pool: ChallengePool, tolerance: ToleranceModel, binding: AuditBinding,
                 challenges_per_response: int = 4) -> None:
        if pool.binding != binding:
            raise ValueError("challenge pool was prepared for a different database or dimension")
        self.pool, self.tolerance, self.binding = pool, tolerance, binding
        self.k = challenges_per_response

    def threshold(self) -> float:
        return self.tolerance.threshold(self.binding.num_documents, self.binding.dimension)

    def audit(self, query: np.ndarray, scores) -> AuditResult:
        """Structural validation, then k FRESH challenges (consumed even if it fails)."""
        try:
            scores = validate_scores(scores, self.binding.num_documents)
        except MalformedResponse as e:
            return AuditResult(False, 0, self.threshold(), (), f"malformed: {e}")
        query = np.asarray(query, dtype=np.float64)
        if query.shape != (self.binding.dimension,):
            raise ValueError("query has the wrong dimension for this auditor")
        return verify_multiple_challenges(query, scores, self.pool.take(self.k), self.threshold())
