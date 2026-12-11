"""Secret audit challenges, prepared offline and each used once.

A challenge is a random vector r in (-1, 1)^M. Storing r would cost 8M bytes, so each
challenge is stored as a 32-byte SEED plus the preprocessed vector w = r^T D (8d bytes):

    seed  <- os.urandom(32)                         (cryptographically secure)
    r     =  expand(seed): SHAKE-256 output, 53 bits per coordinate, mapped to the grid
             { (2k + 1 - 2^53) / 2^53 : k = 0 .. 2^53 - 1 }   (uniform, symmetric, spacing 2^-52)
    w     =  r^T D                                   (needs the trusted D, offline only)

SHAKE-256 is used as a pseudorandom generator: someone who does not know the seed cannot
predict r. Nothing here uses a seeded non-cryptographic RNG.

Secrecy rules enforced in code: `repr` never shows seeds or w; records are handed out by
`take`, which marks them consumed (and appends their IDs to a ledger file when the pool
is stored on disk) so a challenge is never used twice. IDs are random and reveal nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHALLENGE_DOMAIN = b"ciphersearch/audit-challenge/v1\x00"
SEED_BYTES = 32


class PoolExhausted(RuntimeError):
    pass


def expand_challenge(seed: bytes, num_documents: int) -> np.ndarray:
    """Deterministically expand a secret seed into r in (-1, 1)^M (exact float64 values)."""
    if len(seed) != SEED_BYTES:
        raise ValueError("seed must be 32 bytes")
    raw = hashlib.shake_256(CHALLENGE_DOMAIN + seed).digest(8 * num_documents)
    k = (np.frombuffer(raw, dtype="<u8") >> np.uint64(11)).astype(np.int64)  # 53 random bits
    return (2 * k + 1 - (1 << 53)).astype(np.float64) * 2.0**-53  # odd/2^53: exact in float64


@dataclass(frozen=True)
class AuditBinding:
    """What a challenge was prepared for. A pool is refused for anything else."""

    manifest_digest: str  # hex SHA-256 of the trusted manifest
    dimension: int
    num_documents: int

    def to_dict(self) -> dict:
        return {"manifest_digest": self.manifest_digest, "dimension": self.dimension,
                "num_documents": self.num_documents}


@dataclass(frozen=True, repr=False)
class ChallengeRecord:
    challenge_id: str
    seed: bytes
    w: np.ndarray  # r^T D, shape (d,)

    def challenge(self, num_documents: int) -> np.ndarray:
        return expand_challenge(self.seed, num_documents)

    def __repr__(self) -> str:  # never print secret material
        return f"ChallengeRecord(id={self.challenge_id}, <secret>)"


class ChallengePool:
    def __init__(self, binding: AuditBinding, records: list[ChallengeRecord],
                 consumed: set[str] | None = None, ledger: Path | None = None) -> None:
        self.binding, self._records = binding, records
        self._consumed = set(consumed or ())
        self._ledger = ledger

    def __repr__(self) -> str:
        return f"ChallengePool({self.remaining()} unused of {len(self._records)}, {self.binding})"

    def remaining(self) -> int:
        return sum(r.challenge_id not in self._consumed for r in self._records)

    def consumed_ids(self) -> list[str]:
        """Safe to log: IDs only, no challenge contents."""
        return sorted(self._consumed)

    def take(self, k: int) -> list[ChallengeRecord]:
        """Hand out k unused challenges and mark them consumed BEFORE they are used."""
        if k < 1:
            raise ValueError("need at least one challenge")
        fresh = [r for r in self._records if r.challenge_id not in self._consumed][:k]
        if len(fresh) < k:
            raise PoolExhausted(f"only {len(fresh)} unused challenges left; run preprocessing again")
        ids = [r.challenge_id for r in fresh]
        self._consumed.update(ids)
        if self._ledger is not None:
            with open(self._ledger, "a") as f:
                f.write("".join(i + "\n" for i in ids))
                f.flush()
                os.fsync(f.fileno())
        return fresh

    def storage_bytes(self) -> int:
        """Secret state the verifier keeps: seed + w per challenge."""
        return sum(SEED_BYTES + r.w.nbytes for r in self._records)

    # -- private storage -----------------------------------------------------------------
    def save(self, directory: Path) -> None:
        """Write to a client-private directory (mode 0700/0600). Never commit it."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        secrets_path = directory / "challenges.npz"
        with open(os.open(secrets_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            np.savez(f, ids=np.array([r.challenge_id for r in self._records]),
                     seeds=np.frombuffer(b"".join(r.seed for r in self._records), dtype=np.uint8),
                     w=np.stack([r.w for r in self._records]))
        (directory / "binding.json").write_text(json.dumps(self.binding.to_dict(), indent=2))
        ledger = directory / "consumed.txt"
        ledger.write_text("".join(i + "\n" for i in sorted(self._consumed)))
        os.chmod(ledger, 0o600)
        self._ledger = ledger

    @classmethod
    def load(cls, directory: Path) -> "ChallengePool":
        directory = Path(directory)
        binding = AuditBinding(**json.loads((directory / "binding.json").read_text()))
        with np.load(directory / "challenges.npz") as z:
            seeds = z["seeds"].tobytes()
            records = [ChallengeRecord(str(i), seeds[n * SEED_BYTES : (n + 1) * SEED_BYTES], w)
                       for n, (i, w) in enumerate(zip(z["ids"], z["w"]))]
        ledger = directory / "consumed.txt"
        consumed = set(ledger.read_text().split()) if ledger.exists() else set()
        return cls(binding, records, consumed, ledger)


def prepare_audit_challenges(document_matrix: np.ndarray, num_challenges: int,
                             binding: AuditBinding, chunk: int = 256) -> ChallengePool:
    """Trusted offline preprocessing: O(num_challenges * M * d) work, needs the true D."""
    D = np.asarray(document_matrix, dtype=np.float64)
    if D.shape != (binding.num_documents, binding.dimension):
        raise ValueError(f"matrix {D.shape} does not match the binding {binding}")
    records = []
    for start in range(0, num_challenges, chunk):
        n = min(chunk, num_challenges - start)
        seeds = [secrets.token_bytes(SEED_BYTES) for _ in range(n)]
        R = np.stack([expand_challenge(s, len(D)) for s in seeds])
        W = R @ D  # one matrix product for the whole chunk
        records += [ChallengeRecord(secrets.token_hex(8), s, w) for s, w in zip(seeds, W)]
    return ChallengePool(binding, records)


def compute_preprocessed_vector(document_matrix: np.ndarray, challenge: np.ndarray) -> np.ndarray:
    """w = r^T D for one challenge."""
    return np.asarray(challenge, dtype=np.float64) @ np.asarray(document_matrix, dtype=np.float64)
