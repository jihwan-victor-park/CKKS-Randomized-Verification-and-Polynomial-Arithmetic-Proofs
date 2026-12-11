"""Trusted database manifest, and verification of individual records against it.

Trust assumption: the manifest is produced during trusted offline preprocessing and its
digest is PINNED by the client (stored locally, or compared out of band). A manifest or
root sent by the server during a search is never trusted; it is accepted only if its
digest equals the pinned one.

The manifest binds everything a verifier needs to interpret a proof: the tree size (so
the proof shape is fixed), the database version, the embedding model and revision, and
the rule that derives each Matryoshka dimension from the committed 768-d vector.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .merkle import MembershipProof, MerkleTree, hash_leaf, verify_membership
from .serialization import RECORD_FORMAT, DocumentRecord

MANIFEST_FORMAT = "ciphersearch/manifest/v1"
DERIVATION_RULE = ("dimension d: take the first d float32 values of the committed 768-d "
                   "embedding, cast to float64, divide by their L2 norm")


@dataclass(frozen=True)
class DatabaseManifest:
    dataset_name: str
    dataset_version: str
    database_version: str
    num_documents: int
    embedding_model: str
    embedding_revision: str
    committed_dimension: int
    supported_dimensions: tuple[int, ...]
    derivation_rule: str
    merkle_root: str  # hex
    hash_algorithm: str = "sha256"
    tree: str = "rfc6962: leaf H(0x00||record), node H(0x01||l||r), unpaired node promoted"
    record_format: str = RECORD_FORMAT
    manifest_format: str = MANIFEST_FORMAT

    def canonical_bytes(self) -> bytes:
        body = asdict(self)
        body["supported_dimensions"] = list(self.supported_dimensions)
        return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()

    def digest(self) -> bytes:
        return hashlib.sha256(MANIFEST_FORMAT.encode() + b"\x00" + self.canonical_bytes()).digest()

    @property
    def root(self) -> bytes:
        return bytes.fromhex(self.merkle_root)

    def commitment_id(self) -> str:
        """Short identifier for display; the full digest is what is pinned."""
        return self.digest().hex()[:16]

    @classmethod
    def from_json(cls, text: str) -> "DatabaseManifest":
        d = json.loads(text)
        d["supported_dimensions"] = tuple(int(x) for x in d["supported_dimensions"])
        return cls(**d)

    def to_json(self) -> str:
        return self.canonical_bytes().decode()


def load_pinned(manifest_json: str, pinned_digest_hex: str) -> DatabaseManifest:
    """Accept a manifest only if it hashes to the digest the client pinned beforehand."""
    manifest = DatabaseManifest.from_json(manifest_json)
    if manifest.digest().hex() != pinned_digest_hex.lower():
        raise ValueError("manifest does not match the pinned digest")
    return manifest


class AuthenticatedDatabase:
    """Records and tree for one database snapshot (built during trusted preprocessing,
    and also held by the untrusted server, which serves records and proofs from it)."""

    def __init__(self, records: list[DocumentRecord], tree: MerkleTree | None = None) -> None:
        if [r.index for r in records] != list(range(len(records))):
            raise ValueError("record indices must be 0..M-1 in order")
        self.records = records
        self.tree = tree or MerkleTree.from_records([r.encode() for r in records])
        if self.tree.size != len(records):
            raise ValueError("tree size differs from the number of records")

    @classmethod
    def build(cls, doc_ids, texts, embeddings: np.ndarray, database_version: str,
              model: str, revision: str) -> "AuthenticatedDatabase":
        embeddings = np.asarray(embeddings)
        if not (len(doc_ids) == len(texts) == len(embeddings)):
            raise ValueError("ids, texts and embeddings differ in length")
        return cls([DocumentRecord.from_content(database_version, i, d, t, e, model, revision)
                    for i, (d, t, e) in enumerate(zip(doc_ids, texts, embeddings))])

    def manifest(self, dataset_name: str, dataset_version: str,
                 supported_dimensions=(768, 512, 256, 128, 64)) -> DatabaseManifest:
        first = self.records[0]
        return DatabaseManifest(
            dataset_name=dataset_name, dataset_version=dataset_version,
            database_version=first.database_version, num_documents=len(self.records),
            embedding_model=first.embedding_model, embedding_revision=first.embedding_revision,
            committed_dimension=first.embedding_length,
            supported_dimensions=tuple(supported_dimensions), derivation_rule=DERIVATION_RULE,
            merkle_root=self.tree.root.hex())

    def prove(self, index: int) -> tuple[DocumentRecord, MembershipProof]:
        return self.records[index], self.tree.prove(index)


def verify_record(manifest: DatabaseManifest, index: int, record: DocumentRecord,
                  proof: MembershipProof, text: str | None = None,
                  embedding: np.ndarray | None = None) -> tuple[bool, str]:
    """Check one returned record against the TRUSTED manifest. Returns (ok, reason).

    Order: cheap field checks first, then content digests, then the Merkle path.
    """
    if record.index != index:
        return False, "record index differs from the requested index"
    if record.database_version != manifest.database_version:
        return False, "record belongs to a different database version"
    if (record.embedding_model, record.embedding_revision) != (
            manifest.embedding_model, manifest.embedding_revision):
        return False, "record names a different embedding model"
    if record.embedding_length != manifest.committed_dimension:
        return False, "record has the wrong embedding length"
    if text is not None and not record.matches(text, embedding):
        return False, "text or embedding does not match the record's digests"
    if not verify_membership(hash_leaf(record.encode()), proof, index,
                             manifest.num_documents, manifest.root):
        return False, "Merkle proof does not lead to the trusted root"
    return True, "ok"


def derive_dimension(committed: np.ndarray, dimension: int) -> np.ndarray:
    """The manifest's derivation rule, applied to one vector or a matrix of them."""
    from ..plaintext import normalize_embeddings
    committed = np.asarray(committed)
    if committed.dtype != np.float32:
        raise ValueError("derive from the committed float32 embeddings")
    return normalize_embeddings(committed[..., :dimension].astype(np.float64))
