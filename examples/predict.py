"""Excited states of the example molecules with the released model.

    python examples/predict.py [--model cis-mace-paper-s0] [--device cpu]
"""
import argparse
from pathlib import Path

import numpy as np
from ase.io import read

import cismace

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="cis-mace-paper-s0")
ap.add_argument("--device", default=None)
a = ap.parse_args()

paths = sorted((Path(__file__).parent / "molecules").glob("*.xyz"))
molecules = [read(p) for p in paths]
model = cismace.load_model(a.model, device=a.device)
results = cismace.predict(model, molecules, gradients=["S0", "S1", "T1"])

for path, res in zip(paths, results):
    print(f"\n{path.stem}  (E_S0 = {float(res['energy_s0']):.4f} eV, |mu_S0| = {np.linalg.norm(res['ground_dipole']):.2f} D)")
    print("  state   E (eV)      f    |mu| (D)   |SOC to S0| (cm-1)")
    for n in range(3):
        print(f"  S{n + 1}    {res['singlet_energy'][n]:7.3f}  {res['oscillator_strength'][n]:6.3f}  {np.linalg.norm(res['singlet_dipole'][n]):7.2f}")
    for n in range(3):
        print(f"  T{n + 1}    {res['triplet_energy'][n]:7.3f}          {np.linalg.norm(res['triplet_dipole'][n]):7.2f}"
              f"   {np.linalg.norm(res['soc_s0_t'][n]):8.2f}")
    print(f"  |SOC(S1, T1)| = {np.linalg.norm(res['soc_s_t'][0, 0]):.2f} cm-1, |mu(S1 -> S2)| = {np.linalg.norm(res['singlet_interstate_dipole'][0, 1]):.2f} D")
    print(f"  largest |grad E_S1| on an atom = {np.linalg.norm(res['gradient_S0'] + res['gradient_S1'], axis=1).max():.3f} eV/Å")
