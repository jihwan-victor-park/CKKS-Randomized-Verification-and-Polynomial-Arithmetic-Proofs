"""Merkle tree: shape, odd sizes, and every way a membership proof must fail."""

import hashlib

import pytest

from ciphersearch.commitments.merkle import (LEFT, RIGHT, MembershipProof, MerkleTree,
                                             hash_leaf, hash_parent, path_shape, rfc6962_root,
                                             verify_membership)


def leaves(n):
    return [hash_leaf(f"record {i}".encode()) for i in range(n)]


def test_domain_separation_prefixes():
    assert hash_leaf(b"x") == hashlib.sha256(b"\x00x").digest()
    a, b = hash_leaf(b"a"), hash_leaf(b"b")
    assert hash_parent(a, b) == hashlib.sha256(b"\x01" + a + b).digest()
    # An inner node's preimage, presented as a leaf, hashes differently.
    assert hash_leaf(a + b) != hash_parent(a, b)


@pytest.mark.parametrize("n", list(range(1, 70)) + [100, 1000])
def test_root_equals_rfc6962_definition(n):
    assert MerkleTree(leaves(n)).root == rfc6962_root(leaves(n))


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 8, 13, 100, 1000])
def test_every_leaf_verifies(n):
    tree = MerkleTree(leaves(n))
    for i in range(n):
        proof = tree.prove(i)
        assert verify_membership(leaves(n)[i], proof, i, n, tree.root)
        assert len(proof.siblings) == len(path_shape(i, n))


def test_single_document_tree():
    (leaf,) = leaves(1)
    tree = MerkleTree([leaf])
    assert tree.root == leaf and tree.prove(0).siblings == ()
    assert verify_membership(leaf, tree.prove(0), 0, 1, leaf)
    assert not verify_membership(hash_leaf(b"other"), tree.prove(0), 0, 1, leaf)


def test_odd_leaf_is_promoted_not_duplicated():
    a, b, c = leaves(3)
    assert MerkleTree([a, b, c]).root == hash_parent(hash_parent(a, b), c)
    # Duplication would make [a,b,c] and [a,b,c,c] collide; promotion does not.
    assert MerkleTree([a, b, c]).root != MerkleTree([a, b, c, c]).root
    proof = MerkleTree([a, b, c]).prove(2)
    assert proof.siblings == ((LEFT, hash_parent(a, b)),)


def test_proof_size_is_logarithmic():
    for n in (2, 1024, 1025, 4096, 5000, 10_000):
        depth = (n - 1).bit_length()  # ceil(log2 n)
        sizes = [len(MerkleTree(leaves(n)).prove(i).siblings) for i in (0, n // 2, n - 1)]
        assert max(sizes) <= depth
    assert len(MerkleTree(leaves(1024)).prove(5).siblings) == 10  # 320 bytes of hashes


@pytest.fixture(scope="module")
def tree13():
    return MerkleTree(leaves(13))


def test_wrong_leaf_rejected(tree13):
    assert not verify_membership(hash_leaf(b"forged"), tree13.prove(4), 4, 13, tree13.root)


def test_wrong_index_rejected(tree13):
    proof = tree13.prove(4)
    assert not verify_membership(leaves(13)[4], proof, 5, 13, tree13.root)
    # Even a proof relabelled for index 5 fails, because the path is for position 4.
    relabelled = MembershipProof(5, 13, proof.siblings)
    assert not verify_membership(leaves(13)[4], relabelled, 5, 13, tree13.root)


def test_wrong_sibling_hash_rejected(tree13):
    proof = tree13.prove(4)
    side, h = proof.siblings[1]
    bad = MembershipProof(4, 13, proof.siblings[:1] + ((side, bytes(32)),) + proof.siblings[2:])
    assert not verify_membership(leaves(13)[4], bad, 4, 13, tree13.root)


def test_wrong_direction_rejected(tree13):
    proof = tree13.prove(4)
    flipped = tuple((RIGHT if s == LEFT else LEFT, h) for s, h in proof.siblings[:1]) + proof.siblings[1:]
    assert not verify_membership(leaves(13)[4], MembershipProof(4, 13, flipped), 4, 13, tree13.root)


def test_wrong_root_rejected(tree13):
    assert not verify_membership(leaves(13)[4], tree13.prove(4), 4, 13, MerkleTree(leaves(12)).root)


def test_wrong_tree_size_rejected(tree13):
    """The size comes from the trusted manifest; a proof for another size fails."""
    proof = tree13.prove(4)
    assert not verify_membership(leaves(13)[4], proof, 4, 14, tree13.root)
    assert not verify_membership(leaves(13)[4], proof, 13, 13, tree13.root)  # out of range


def test_truncated_or_padded_proof_rejected(tree13):
    proof = tree13.prove(4)
    short = MembershipProof(4, 13, proof.siblings[:-1])
    long = MembershipProof(4, 13, proof.siblings + ((RIGHT, bytes(32)),))
    for bad in (short, long):
        assert not verify_membership(leaves(13)[4], bad, 4, 13, tree13.root)


def test_proof_wire_format_round_trip(tree13):
    proof = tree13.prove(11)
    data = proof.encode()
    assert MembershipProof.decode(data) == proof
    assert len(data) == 17 + 33 * len(proof.siblings)
    assert MembershipProof.from_dict(proof.to_dict()) == proof
    with pytest.raises(ValueError):
        MembershipProof.decode(data[:-1])


def test_empty_tree_refused():
    with pytest.raises(ValueError):
        MerkleTree([])
