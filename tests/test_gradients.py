"""Gradients by automatic differentiation against central finite differences (exact eigenvector derivatives, eig_eps = 0)."""
import numpy as np

import cismace
from conftest import small_model


def test_gradients_match_finite_differences(benzaldehyde):
    model = small_model(eig_eps=0.0)
    states = ["S0", "S1", "S2", "T1"]
    res = cismace.predict(model, [benzaldehyde], gradients=states)[0]

    def energies(mol):
        r = cismace.predict(model, [mol])[0]
        return dict(S0=float(r["energy_s0"]), S1=r["singlet_energy"][0], S2=r["singlet_energy"][1], T1=r["triplet_energy"][0])

    h = 1e-4
    for atom, axis in ((0, 0), (1, 2), (7, 1), (12, 0)):
        plus, minus = benzaldehyde.copy(), benzaldehyde.copy()
        plus.positions[atom, axis] += h
        minus.positions[atom, axis] -= h
        ep, em = energies(plus), energies(minus)
        for s in states:
            fd = (ep[s] - em[s]) / (2 * h)
            ad = res[f"gradient_{s}"][atom, axis]
            assert abs(fd - ad) < 1e-6 * max(1.0, abs(fd)), (s, atom, axis, fd, ad)
