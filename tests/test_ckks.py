"""Real CKKS: every assertion here runs actual encryption."""

import numpy as np
import pytest

from ciphersearch.ckks_backend import Evaluation, galois_element, to_bytes
from ciphersearch.config import CkksParams

VALUES = np.array([1.5, -2.25, 0.0, 3.125, -0.001])


@pytest.fixture(scope="module")
def ev(client):
    return Evaluation(client.params, client.galois_keys([1, 2, 5, -1]))


def test_round_trip_with_negative_and_decimal_values(client):
    assert np.allclose(client.decrypt(client.encrypt(VALUES))[:5], VALUES, atol=1e-7)


def test_homomorphic_addition(client, ev):
    a = client.encrypt(VALUES)
    ev.add_inplace(a, client.encrypt(2 * VALUES))
    assert np.allclose(client.decrypt(a)[:5], 3 * VALUES, atol=1e-7)


def test_plaintext_multiplication_keeps_two_components(client, ev):
    out = ev.multiply_plain(client.encrypt(VALUES), ev.encode(np.array([2.0, 3, 4, 5, 6])))
    ev.rescale(out)
    assert out.size() == 2  # no relinearization needed
    assert np.allclose(client.decrypt(out)[:5], VALUES * [2, 3, 4, 5, 6], atol=1e-6)


@pytest.mark.parametrize("step", [1, 2, 5, -1])
def test_positive_rotation_is_left(client, ev, step):
    ramp = np.arange(ev.slots, dtype=float)
    out = client.decrypt(ev.rotate(client.encrypt(ramp), step))
    assert np.allclose(out, np.roll(ramp, -step), atol=1e-4)


def test_rotation_without_its_key_is_refused(ev, client):
    with pytest.raises(ValueError, match="no Galois key"):
        ev.rotate(client.encrypt(VALUES), 3)


def test_galois_element_wraps_mod_2n():
    assert galois_element(1, 8192) == 3
    assert galois_element(-1, 8192) * 3 % 16384 == 1


def test_encryption_is_randomized(client):
    a, b = client.encrypt(VALUES), client.encrypt(VALUES)
    assert to_bytes(a) != to_bytes(b)
    assert np.allclose(client.decrypt(a), client.decrypt(b), atol=1e-6)


def test_wrong_key_decrypts_to_noise(client):
    from ciphersearch.client import ClientCrypto
    other = ClientCrypto(client.params)
    assert np.max(np.abs(other.decrypt(client.encrypt(VALUES)))) > 1e3


def test_seeded_ciphertext_is_half_size_and_decrypts(client):
    seeded, full = client.encrypt_bytes(VALUES), to_bytes(client.encrypt(VALUES))
    assert len(seeded) < 0.6 * len(full)
    assert np.allclose(client.decrypt(client.ev.load_ciphertext(seeded))[:5], VALUES, atol=1e-7)


def test_insecure_parameters_are_rejected():
    with pytest.raises(ValueError):
        Evaluation(CkksParams(ring_dimension=4096, modulus_bits=(60, 40, 40, 60)))


def test_shrinking_preserves_the_message(client, ev):
    ct = ev.multiply_plain(client.encrypt(VALUES), ev.encode(np.ones(ev.slots)))
    ev.rescale(ct)
    before = len(to_bytes(ct))
    ev.shrink(ct)
    assert len(to_bytes(ct)) < 0.6 * before
    assert np.allclose(client.decrypt(ct)[:5], VALUES, atol=1e-6)
