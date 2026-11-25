"""The released weights reproduce the values of the implementation used for the paper (tests/reference_*.json, GPU, FP32)."""
import json
from pathlib import Path

import numpy as np
import pytest

import cismace
from cismace.pretrained import resolve

REFERENCES = sorted(Path(__file__).parent.glob("reference_*seed0.json"))


def weights_available(name, registry=None):
    try:
        resolve(name, registry)
        return True
    except FileNotFoundError:
        return False


@pytest.mark.pretrained
@pytest.mark.parametrize("reference", REFERENCES, ids=lambda p: p.stem)
def test_reference_values(reference, example_molecules):
    ref_all = json.loads(reference.read_text())
    name = ref_all.get("model", "cis-mace-paper-s0")
    if not weights_available(name):
        pytest.skip(f"weights of {name} not found")
    model = cismace.load_model(name, device="cpu", cueq=False)
    mols = sorted(ref_all["molecules"])
    results = cismace.predict(model, [example_molecules[m] for m in mols], gradients=["S0", "S1"])
    for mol, res in zip(mols, results):
        ref = ref_all["molecules"][mol]
        assert np.allclose(res["singlet_energy"], ref["singlet_energy"], atol=2e-4), mol
        assert np.allclose(res["triplet_energy"], ref["triplet_energy"], atol=2e-4), mol
        assert abs(float(res["energy_s0"]) - ref["energy_s0"]) < 2e-3, mol
        assert np.allclose(np.linalg.norm(res["transition_dipole"], axis=-1), ref["transition_dipole_norm"], atol=2e-3), mol
        assert abs(np.linalg.norm(res["ground_dipole"]) - ref["ground_dipole_norm"]) < 2e-3, mol
        assert np.allclose(np.linalg.norm(res["soc_s0_t"], axis=-1), ref["soc_s0_t_norm"], atol=2e-2), mol
        assert abs(np.linalg.norm(res["gradient_S0"]) - ref["gradient_S0_norm"]) < 2e-3, mol
        assert abs(np.linalg.norm(res["gradient_S1"]) - ref["gradient_S1_norm"]) < 2e-3, mol


@pytest.mark.pretrained
def test_s0_mace_calculator(example_molecules):
    """CISMACECalculator with the S0-only MACE: E = E_S0(MACE) + ω_S1(CIS-MACE), F = F_S0(MACE) − ∇ω_S1."""
    from cismace import CISMACECalculator
    if not (weights_available("cis-mace-paper-noneq-s0") and weights_available("mace-s0-paper-noneq", cismace.S0_MACE)):
        pytest.skip("weights not found")
    mol = example_molecules["benzaldehyde"].copy()
    model = cismace.load_model("cis-mace-paper-noneq-s0", device="cpu", cueq=False)
    s0 = cismace.load_s0_mace("mace-s0-paper-noneq", device="cpu")
    ref = mol.copy()
    ref.calc = s0
    e0, f0 = ref.get_potential_energy(), ref.get_forces()
    res = cismace.predict(model, [mol], gradients=["S1"])[0]
    mol.calc = CISMACECalculator(model, state="S1", s0_calculator=s0)
    assert abs(mol.get_potential_energy() - (e0 + float(res["singlet_energy"][0]))) < 1e-6
    assert np.allclose(mol.get_forces(), f0 - res["gradient_S1"], atol=1e-6)
