"""Geometry optimisation of a molecule in an excited state (ASE, BFGS) with models trained with off-equilibrium structures.

The excitation energy comes from CIS-MACE and the S0 energy from the S0-only MACE (--s0 mace, as in the paper) or from CIS-MACE itself
(--s0 cis-mace). The models cis-mace-paper-s* were trained on equilibrium geometries only and are not suited to this; use
cis-mace-paper-noneq-s*. Check important results against reference calculations (see "Scope and limitations" in the README).

    python examples/optimize_s1.py [--xyz examples/molecules/benzaldehyde.xyz] [--state S1] [--s0 mace] [--fmax 0.01]
"""
import argparse
from pathlib import Path

from ase.io import read, write
from ase.optimize import BFGS

import cismace
from cismace import CISMACECalculator
from cismace.predict import parse_state

ap = argparse.ArgumentParser()
ap.add_argument("--xyz", default=str(Path(__file__).parent / "molecules" / "benzaldehyde.xyz"))
ap.add_argument("--state", default="S1")
ap.add_argument("--model", default="cis-mace-paper-noneq-s0")
ap.add_argument("--s0", choices=["mace", "cis-mace"], default="mace", help="source of the S0 energy and gradient")
ap.add_argument("--s0-model", default="mace-s0-paper-noneq")
ap.add_argument("--fmax", type=float, default=0.01, help="eV/Å")
a = ap.parse_args()

kind, n = parse_state(a.state)
key = "singlet_energy" if kind == "S" else "triplet_energy"
model = cismace.load_model(a.model)
atoms = read(a.xyz)
s0 = cismace.load_s0_mace(a.s0_model) if a.s0 == "mace" else None
atoms.calc = CISMACECalculator(model, state=a.state, s0_calculator=s0)
e_start = atoms.get_potential_energy()
vertical = float(atoms.calc.results[key][n - 1])
converged = BFGS(atoms, logfile=None).run(fmax=a.fmax, steps=500)
e_min = atoms.get_potential_energy()
gap = float(atoms.calc.results[key][n - 1])
print(f"{a.state}: converged {converged}; vertical excitation {vertical:.3f} eV, relaxation {e_start - e_min:.3f} eV, "
      f"E({a.state}) − E(S0) at the {a.state} minimum {gap:.3f} eV")
out = f"{Path(a.xyz).stem}_{a.state}_min.xyz"
write(out, atoms)
print("structure written to", out)
