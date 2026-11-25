"""Invariance of energies and equivariance of vectors under rotation, translation and atom order; batches do not mix."""
import numpy as np

import cismace
from conftest import random_rotation, small_model


def same_up_to_sign(a, b, atol):
    """Rows of a and b (…, 3) equal up to the sign of each row."""
    d = np.minimum(np.abs(a - b).max(-1), np.abs(a + b).max(-1))
    return bool((d < atol).all())


def test_rotation_translation(benzaldehyde):
    model = small_model()
    Q = random_rotation(1)
    moved = benzaldehyde.copy()
    moved.positions = benzaldehyde.positions @ Q.T + np.array([0.3, -1.2, 2.0])
    a, b = cismace.predict(model, [benzaldehyde, moved])
    for key in ("singlet_energy", "triplet_energy", "energy_s0"):
        assert np.allclose(a[key], b[key], atol=1e-8), key
    assert np.allclose(a["ground_dipole"] @ Q.T, b["ground_dipole"], atol=1e-8)
    assert np.allclose(a["singlet_dipole"] @ Q.T, b["singlet_dipole"], atol=1e-7)
    assert np.allclose(a["triplet_dipole"] @ Q.T, b["triplet_dipole"], atol=1e-7)
    assert same_up_to_sign(a["transition_dipole"] @ Q.T, b["transition_dipole"], 1e-7)
    assert same_up_to_sign(a["soc_s0_t"] @ Q.T, b["soc_s0_t"], 1e-6)                      # axial vector: proper rotations only


def test_atom_order(benzaldehyde):
    model = small_model()
    perm = np.random.default_rng(2).permutation(len(benzaldehyde))
    shuffled = benzaldehyde[perm]
    a, b = cismace.predict(model, [benzaldehyde, shuffled], gradients=["S1"])
    for key in ("singlet_energy", "triplet_energy", "energy_s0", "ground_dipole", "singlet_dipole"):
        assert np.allclose(a[key], b[key], atol=1e-7), key
    assert same_up_to_sign(a["transition_dipole"], b["transition_dipole"], 1e-7)
    assert np.allclose(a["gradient_S1"][perm], b["gradient_S1"], atol=1e-7)


def test_batch_independence(example_molecules):
    model = small_model()
    mols = list(example_molecules.values())
    together = cismace.predict(model, mols, batch_size=len(mols))
    alone = [cismace.predict(model, [m])[0] for m in mols]
    for x, y in zip(together, alone):
        for key in ("singlet_energy", "triplet_energy", "energy_s0"):
            assert np.allclose(x[key], y[key], atol=1e-8), key
