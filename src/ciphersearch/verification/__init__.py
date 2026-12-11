"""Client-side randomized auditing of decrypted search results.

CLIENT ONLY: holds secret challenges. The server must never import this package
(`tests/test_challenge_pool.py` checks it).
"""

from .challenge_pool import (AuditBinding, ChallengePool, ChallengeRecord, PoolExhausted,
                             compute_preprocessed_vector, expand_challenge,
                             prepare_audit_challenges)
from .randomized_audit import (AuditResult, Auditor, MalformedResponse,
                               calculate_verification_residual, validate_scores,
                               verify_multiple_challenges, verify_result)
from .tolerance import ToleranceModel, calibrate_error_rms, fp_error_bound

__all__ = ["AuditBinding", "AuditResult", "Auditor", "ChallengePool", "ChallengeRecord",
           "MalformedResponse", "PoolExhausted", "ToleranceModel", "calculate_verification_residual",
           "calibrate_error_rms", "compute_preprocessed_vector", "expand_challenge",
           "fp_error_bound", "prepare_audit_challenges", "validate_scores",
           "verify_multiple_challenges", "verify_result"]
