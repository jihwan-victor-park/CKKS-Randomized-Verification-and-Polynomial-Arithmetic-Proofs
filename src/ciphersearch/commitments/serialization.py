"""Canonical, unambiguous bytes for each committed document record.

Why this matters: a hash commits to BYTES. If two different records could serialize to
the same bytes ("ab" + "c" versus "a" + "bc"), the commitment would not pin down the
record. Every field below is therefore written as

    [4-byte big-endian length][field bytes]

in a fixed order, after a format tag. A length-prefixed encoding of a fixed number of
fields is injective: the lengths say exactly where each field ends.

Embedding bytes: the stored float32 vector, little-endian ("<f4"), C order, shape (768,).
Its dtype and length are fields of the record too, so the same bytes cannot be
reinterpreted as a different array.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np

RECORD_FORMAT = "ciphersearch/record/v1"
EMBEDDING_DTYPE = "<f4"


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def field(data: bytes) -> bytes:
    if len(data) >= 2**32:
        raise ValueError("field too long")
    return struct.pack(">I", len(data)) + data


def embedding_bytes(vector: np.ndarray) -> bytes:
    """Canonical bytes of one embedding. Refuses anything that would round silently."""
    vector = np.asarray(vector)
    if vector.ndim != 1:
        raise ValueError("expected a 1-D embedding")
    if vector.dtype != np.float32:
        raise ValueError(f"committed embeddings are float32, got {vector.dtype}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding contains NaN or infinity")
    return np.ascontiguousarray(vector, dtype=EMBEDDING_DTYPE).tobytes()


@dataclass(frozen=True)
class DocumentRecord:
    """What one Merkle leaf commits to. Text and embedding enter only as digests."""

    database_version: str
    index: int
    doc_id: str
    text_sha256: bytes
    embedding_model: str
    embedding_revision: str
    embedding_length: int
    embedding_sha256: bytes

    @classmethod
    def from_content(cls, database_version: str, index: int, doc_id: str, text: str,
                     embedding: np.ndarray, model: str, revision: str) -> "DocumentRecord":
        return cls(database_version, int(index), str(doc_id), sha256(text.encode("utf-8")),
                   model, revision, int(np.asarray(embedding).shape[0]),
                   sha256(embedding_bytes(embedding)))

    def encode(self) -> bytes:
        if not 0 <= self.index < 2**64:
            raise ValueError("index out of range")
        if len(self.text_sha256) != 32 or len(self.embedding_sha256) != 32:
            raise ValueError("digests must be 32 bytes")
        parts = [RECORD_FORMAT.encode(), self.database_version.encode("utf-8"),
                 struct.pack(">Q", self.index), self.doc_id.encode("utf-8"), self.text_sha256,
                 self.embedding_model.encode("utf-8"), self.embedding_revision.encode("utf-8"),
                 EMBEDDING_DTYPE.encode(), struct.pack(">I", self.embedding_length),
                 self.embedding_sha256]
        return b"".join(field(p) for p in parts)

    def matches(self, text: str, embedding: np.ndarray | None = None) -> bool:
        """Does this record describe exactly this text (and embedding, if given)?"""
        if sha256(text.encode("utf-8")) != self.text_sha256:
            return False
        if embedding is None:
            return True
        return (int(np.asarray(embedding).shape[0]) == self.embedding_length
                and sha256(embedding_bytes(embedding)) == self.embedding_sha256)

    def to_dict(self) -> dict:
        return {"database_version": self.database_version, "index": self.index,
                "doc_id": self.doc_id, "text_sha256": self.text_sha256.hex(),
                "embedding_model": self.embedding_model,
                "embedding_revision": self.embedding_revision,
                "embedding_length": self.embedding_length,
                "embedding_sha256": self.embedding_sha256.hex()}

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentRecord":
        return cls(str(d["database_version"]), int(d["index"]), str(d["doc_id"]),
                   bytes.fromhex(d["text_sha256"]), str(d["embedding_model"]),
                   str(d["embedding_revision"]), int(d["embedding_length"]),
                   bytes.fromhex(d["embedding_sha256"]))
