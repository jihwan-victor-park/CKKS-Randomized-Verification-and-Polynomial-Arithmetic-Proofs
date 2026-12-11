"""Merkle tree with membership proofs, using the RFC 6962 (Certificate Transparency) shape.

    leaf hash    H(0x00 || record bytes)
    parent hash  H(0x01 || left || right)          H = SHA-256

The two prefixes keep a leaf from ever being mistaken for an inner node (a "second
preimage" trick against trees that hash both the same way).

Odd numbers of nodes: an unpaired node at the end of a level is PROMOTED unchanged to the
next level. It is never duplicated. Duplicating it (as Bitcoin does) gives the lists
[a, b, c] and [a, b, c, c] the same root, CVE-2012-2459. Promotion gives exactly RFC 6962's
recursive definition (checked against it in the tests).

A membership proof lists the sibling hash at each level where the node has one, with its
side. The verifier does not trust the proof's sides or length: it derives the expected
path shape from (index, tree size), and the tree size comes from the trusted manifest.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

LEAF_PREFIX, NODE_PREFIX = b"\x00", b"\x01"
HASH_BYTES = 32
LEFT, RIGHT = "L", "R"


def hash_leaf(record_bytes: bytes) -> bytes:
    return hashlib.sha256(LEAF_PREFIX + record_bytes).digest()


def hash_parent(left: bytes, right: bytes) -> bytes:
    if len(left) != HASH_BYTES or len(right) != HASH_BYTES:
        raise ValueError("child hashes must be 32 bytes")
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def path_shape(index: int, size: int) -> list[str]:
    """Sides of the siblings on the path from leaf `index` to the root, bottom up.

    LEFT means the sibling is on the left (our node is a right child). Levels where the
    node is the unpaired last one contribute nothing.
    """
    if size < 1 or not 0 <= index < size:
        raise ValueError(f"index {index} outside a tree of {size} leaves")
    sides = []
    while size > 1:
        if index % 2 == 1:
            sides.append(LEFT)
        elif index + 1 < size:
            sides.append(RIGHT)
        index, size = index // 2, (size + 1) // 2
    return sides


@dataclass(frozen=True)
class MembershipProof:
    index: int
    tree_size: int
    siblings: tuple[tuple[str, bytes], ...]  # (side, hash), bottom up

    def sibling_bytes(self) -> int:
        return HASH_BYTES * len(self.siblings)

    def encode(self) -> bytes:
        """Wire form: index u64, size u64, count u8, then (side byte, 32-byte hash) each."""
        out = struct.pack(">QQB", self.index, self.tree_size, len(self.siblings))
        return out + b"".join((b"\x00" if s == LEFT else b"\x01") + h for s, h in self.siblings)

    @classmethod
    def decode(cls, data: bytes) -> "MembershipProof":
        if len(data) < 17:
            raise ValueError("truncated proof")
        index, size, count = struct.unpack(">QQB", data[:17])
        if len(data) != 17 + count * (1 + HASH_BYTES):
            raise ValueError("proof length does not match its sibling count")
        siblings, pos = [], 17
        for _ in range(count):
            side = data[pos]
            if side not in (0, 1):
                raise ValueError("bad side byte")
            siblings.append((LEFT if side == 0 else RIGHT, data[pos + 1 : pos + 1 + HASH_BYTES]))
            pos += 1 + HASH_BYTES
        return cls(index, size, tuple(siblings))

    def to_dict(self) -> dict:
        return {"index": self.index, "tree_size": self.tree_size,
                "siblings": [[s, h.hex()] for s, h in self.siblings]}

    @classmethod
    def from_dict(cls, d: dict) -> "MembershipProof":
        return cls(int(d["index"]), int(d["tree_size"]),
                   tuple((str(s), bytes.fromhex(h)) for s, h in d["siblings"]))


class MerkleTree:
    """All levels kept in memory: about 2M hashes (64 bytes per leaf)."""

    def __init__(self, leaves: list[bytes]) -> None:
        if not leaves:
            raise ValueError("a Merkle tree needs at least one leaf")
        if any(len(h) != HASH_BYTES for h in leaves):
            raise ValueError("leaf hashes must be 32 bytes")
        self.levels = [list(leaves)]
        while len(self.levels[-1]) > 1:
            level = self.levels[-1]
            nxt = [hash_parent(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
            if len(level) % 2:
                nxt.append(level[-1])  # promote, never duplicate
            self.levels.append(nxt)

    @classmethod
    def from_records(cls, record_bytes: list[bytes]) -> "MerkleTree":
        return cls([hash_leaf(r) for r in record_bytes])

    @property
    def size(self) -> int:
        return len(self.levels[0])

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    def stored_hashes(self) -> int:
        return sum(len(level) for level in self.levels)

    def prove(self, index: int) -> MembershipProof:
        """Sibling at every level where the node has one (same walk as `path_shape`)."""
        if not 0 <= index < self.size:
            raise ValueError(f"index {index} outside a tree of {self.size} leaves")
        siblings, i = [], index
        for level in self.levels[:-1]:
            if i % 2 == 1:
                siblings.append((LEFT, level[i - 1]))
            elif i + 1 < len(level):
                siblings.append((RIGHT, level[i + 1]))
            i //= 2
        return MembershipProof(index, self.size, tuple(siblings))


def verify_membership(leaf_hash: bytes, proof: MembershipProof, index: int, tree_size: int,
                      trusted_root: bytes) -> bool:
    """True iff `leaf_hash` sits at `index` of the tree of `tree_size` leaves with that root.

    `index` and `tree_size` are the verifier's own expectations, not the proof's claims;
    both must agree with the proof, and the proof's sides must equal the derived shape.
    """
    try:
        expected = path_shape(index, tree_size)
    except ValueError:
        return False
    if proof.index != index or proof.tree_size != tree_size:
        return False
    if [s for s, _ in proof.siblings] != expected:
        return False
    node = leaf_hash
    for side, sibling in proof.siblings:
        if len(sibling) != HASH_BYTES:
            return False
        node = hash_parent(sibling, node) if side == LEFT else hash_parent(node, sibling)
    return node == trusted_root


def rfc6962_root(leaves: list[bytes]) -> bytes:
    """RFC 6962 section 2.1 recursive definition, used only to cross-check MerkleTree."""
    n = len(leaves)
    if n == 1:
        return leaves[0]
    k = 1 << ((n - 1).bit_length() - 1)  # largest power of two < n
    return hash_parent(rfc6962_root(leaves[:k]), rfc6962_root(leaves[k:]))
