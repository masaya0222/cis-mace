"""Energies and forces of S0, S1 and T1 through the ASE calculator.

The released models were trained on ground-state equilibrium geometries; see "Scope" in the README before running
geometry optimisations or dynamics with them.

    python examples/ase_calculator.py [--xyz examples/molecules/benzaldehyde.xyz]
"""
import argparse
from pathlib import Path

import numpy as np
from ase.io import read

import cismace
from cismace import CISMACECalculator

ap = argparse.ArgumentParser()
ap.add_argument("--xyz", default=str(Path(__file__).parent / "molecules" / "benzaldehyde.xyz"))
ap.add_argument("--model", default="cis-mace-paper-s0")
a = ap.parse_args()

model = cismace.load_model(a.model)
atoms = read(a.xyz)
for state in ("S0", "S1", "T1"):
    atoms.calc = CISMACECalculator(model, state=state)
    e, f, mu = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_dipole_moment()
    print(f"{state}: E = {e:.4f} eV, max |F| = {np.linalg.norm(f, axis=1).max():.3f} eV/Å, |dipole| = {np.linalg.norm(mu):.3f} e·Å")
r = atoms.calc.results                                                          # every output at this geometry
print("S1–S3 (eV):", np.round(r["singlet_energy"][:3], 3), " T1–T3 (eV):", np.round(r["triplet_energy"][:3], 3))
