# CIS-MACE

**An excited-state machine-learning potential with an explicit electronic-state representation**

CIS-MACE predicts the low-lying singlet and triplet excited states of organic molecules. A [MACE](https://github.com/ACEsuit/mace)
network corrects an extended-Hückel effective Fock matrix and the two-electron integrals, and singlet and triplet configuration
interaction singles (CIS) are solved in a fixed active space of 16 occupied and 16 virtual orbitals. Excitation energies, transition
dipoles, excited-state dipoles, excited-to-excited transition dipoles and spin–orbit couplings all come from the same CIS state vectors,
and their gradients from automatic differentiation. The released models give S1–S10 and T1–T10 of closed-shell molecules of
H, C, N, O and F at the TD-ωB97X-D/6-31G(d) level.

- Paper: M. Hagai, K. J. Fujimoto, T. Yanai, *CIS-MACE: An Excited-State Machine-Learning Potential with an Explicit Electronic-State Representation*, ChemRxiv (2026), [doi:10.26434/chemrxiv.15012995/v2](https://doi.org/10.26434/chemrxiv.15012995/v2)
- Training data: Zenodo, [doi:10.5281/zenodo.24538813](https://doi.org/10.5281/zenodo.24538813)

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Outputs](#outputs)
- [Pretrained models](#pretrained-models)
- [Training](#training)
- [Scope and limitations](#scope-and-limitations)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Installation

Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform first, then:

```bash
git clone https://github.com/masaya0222/cis-mace.git
cd cis-mace
pip install -e .
```

This installs `mace-torch` 0.3.16, `e3nn` 0.4.4, ASE and the commands `cismace-predict` and `cismace-train`. The MACE blocks run with
e3nn on CPUs and GPUs. On NVIDIA GPUs, [cuEquivariance](https://github.com/NVIDIA/cuEquivariance) makes them faster and is used
automatically when installed:

```bash
pip install -e ".[cueq-cu12]"    # or ".[cueq-cu13]" for CUDA 13
```

The exact environment of the paper (Python 3.12, PyTorch 2.14.1 + CUDA 13.0, cuEquivariance 0.13.0) is in
`envs/requirements-paper.txt`.

## Quick start

### Python

```python
from ase.io import read
import cismace

model = cismace.load_model("cis-mace-paper-s0")            # weights/cis-mace-paper-s0.pt; GPU if available
mol = read("examples/molecules/benzaldehyde.xyz")
res = cismace.predict(model, [mol], gradients=["S0", "S1", "T1"])[0]

res["singlet_energy"]       # S1–S10 excitation energies (eV)
res["oscillator_strength"]  # S0 → S1–S10
res["soc_s0_t"]             # S0–T1…T10 spin–orbit couplings (cm⁻¹)
res["gradient_S1"]          # ∇(E_S1 − E_S0), eV/Å
```

`cismace.predict` takes a list of `ase.Atoms` or `(atomic numbers, positions in Å)` pairs and returns one dictionary of NumPy arrays per
molecule. `examples/predict.py` prints a table for the example molecules. For geometry optimisation load
`cis-mace-paper-noneq-s0` instead (see [Pretrained models](#pretrained-models)).

### ASE calculator

```python
from cismace import CISMACECalculator

model = cismace.load_model("cis-mace-paper-noneq-s0")      # trained with off-equilibrium structures
mol.calc = CISMACECalculator(model, state="S1")             # "S0", "S1", …, "T1", …
mol.get_potential_energy()                                  # E_S0 + ω_S1 (eV)
mol.get_forces()                                            # −∇E (eV/Å)
mol.calc.results["transition_dipole"]                       # every output of cismace.predict
```

`examples/optimize_s1.py` optimises the S1 geometry of benzaldehyde with BFGS, taking S0 from the S0-only MACE
(see [Pretrained models](#s0-only-mace)).

### Command line

```bash
cismace-predict examples/molecules/*.xyz --gradients S1 T1 -o predictions.json
```

Every frame of every file is one molecule; `-o out.npz` writes NumPy arrays instead of JSON.

## Outputs

K = 10 states for the released models. States are adiabatic, in energy order. The sign of each state vector is arbitrary, so quantities
that depend on one state's sign (transition dipoles, excited-to-excited transition dipoles, spin–orbit couplings) are defined up to
that sign.

| key | shape | unit | |
|---|---|---|---|
| `energy_s0` | () | eV | S0 total energy |
| `singlet_energy` | (K,) | eV | S1…SK excitation energies, E(Sn) − E(S0) |
| `triplet_energy` | (K,) | eV | T1…TK excitation energies, E(Tm) − E(S0) |
| `transition_dipole` | (K, 3) | e·bohr | S0 → Sn transition dipoles |
| `oscillator_strength` | (K,) | | S0 → Sn, 2/3 ω \|μ\|² |
| `ground_dipole` | (3,) | D | S0 dipole |
| `singlet_dipole` | (K, 3) | D | excited-state dipoles of S1…SK |
| `singlet_interstate_dipole` | (K, K, 3) | D | Sn → Sm transition dipoles (zero diagonal) |
| `triplet_dipole` | (K, 3) | D | excited-state dipoles of T1…TK |
| `triplet_interstate_dipole` | (K, K, 3) | D | Tn → Tm transition dipoles (zero diagonal) |
| `soc_s0_t` | (K, 3) | cm⁻¹ | S0–Tm spin–orbit couplings (Cartesian components of the reduced vector) |
| `soc_s_t` | (K, K, 3) | cm⁻¹ | Sn–Tm spin–orbit couplings, `[n, m]` |
| `energy_s0_residual` | () | eV | S0 energy minus the element references |
| `gradient_S0` | (atoms, 3) | eV/Å | ∇E(S0) (with `gradients=["S0"]`) |
| `gradient_Sn`, `gradient_Tn` | (atoms, 3) | eV/Å | gradients of the excitation energies, ∇(E − E_S0) |

Matrix products run in full FP32 (TF32 off). Predictions with cuEquivariance and with e3nn agree within 10⁻⁴ eV.

## Pretrained models

| name | training data | seed | best epoch / epochs |
|---|---|---|---|
| `cis-mace-paper-s0` | equilibrium structures | 0 | 232 / 272 |
| `cis-mace-paper-s1` | equilibrium structures | 1 | 286 / 300 |
| `cis-mace-paper-s2` | equilibrium structures | 2 | 267 / 300 |
| `cis-mace-paper-noneq-s0` | + off-equilibrium structures | 0 | 283 / 300 |
| `cis-mace-paper-noneq-s1` | + off-equilibrium structures | 1 | 247 / 287 |
| `cis-mace-paper-noneq-s2` | + off-equilibrium structures | 2 | 300 / 300 |

All six have the same architecture (1,031,461 parameters) and are independent training runs; the paper reports the mean and
standard deviation over the three seeds of each kind.

- `cis-mace-paper-s*` (`configs/cis-mace-paper.yaml`): 45,000 QCDGE molecules with up to ten heavy atoms (H, C, N, O, F) at their
  ground-state equilibrium geometries, with TD-ωB97X-D/6-31G(d) energies and gradients of S0, S1–S10 and T1–T10, transition
  dipoles, excited-state dipoles, excited-to-excited transition dipoles and spin–orbit couplings. These are the main models of the
  paper, for properties at equilibrium structures.
- `cis-mace-paper-noneq-s*` (`configs/cis-mace-paper-noneq.yaml`): the same data plus 18,531 off-equilibrium structures of the
  training molecules (thermal structures from GFN2-xTB at 300–1000 K and structures from S1 and S2 dynamics, from the public
  data of LEH-MACE, with references at the same level: energies, S0, S1–S3 and T1–T3 gradients, transition dipoles and spin–orbit
  couplings). The paper
  uses these models for S1 geometry optimisation (`examples/optimize_s1.py`).

### S0-only MACE

| name | training data |
|---|---|
| `mace-s0-paper` | equilibrium structures |
| `mace-s0-paper-noneq` | + off-equilibrium structures |

Two standard MACE models (mace-torch format; 128 channels, L = 1, two interactions, 5 Å cutoff) trained on the S0 energies and
gradients of the same structures as `cis-mace-paper-s*` and `cis-mace-paper-noneq-s*`. In the S1 optimisations of the paper, the S0
energy and gradient came either from these models or from CIS-MACE itself; the excitation energy always comes from CIS-MACE.

```python
s0 = cismace.load_s0_mace("mace-s0-paper-noneq")            # mace.calculators.MACECalculator, float64
mol.calc = CISMACECalculator(cismace.load_model("cis-mace-paper-noneq-s0"), state="S1", s0_calculator=s0)
```

## Training

The training data are four `.npz` files with the same molecules in the same order; `docs/data_format.md` lists the keys.
Set their paths in a copy of `configs/cis-mace-paper.yaml` and run

```bash
cismace-train configs/cis-mace-paper.yaml --set training.seed=0 out=runs/cis-mace-s0
```

Any key can be overridden with `--set section.key=value`. The run writes `log.csv`, `model.pt` (the best validation epoch, in the
format of the released weights) and `metrics.json` (test errors). One run of `cis-mace-paper` took 25–29 h on one NVIDIA A100
80 GB (peak memory 23 GB); with `training.accumulate=2` it fits a 24 GB GPU (the `noneq` runs took 24–32 h on one RTX 4090).
`examples/train_quick.yaml` runs two epochs on 600 molecules. Rows of subset `extra` in the data files (the off-equilibrium
structures of `cis-mace-paper-noneq`) join the training molecules but not the normalisation constants.

The loss compares, after choosing the signs of the state vectors jointly for each molecule, the excitation energies, transition dipoles,
excited-state and excited-to-excited dipoles, spin–orbit couplings, gradients of S1–S3 and T1–T3, the ground-state dipole and the S0
energy and gradient (`cismace/training/loss.py`).

## Scope and limitations

- Closed-shell, neutral molecules of H, C, N, O and F; other elements raise an error.
- `cis-mace-paper-s*` were trained on ground-state equilibrium geometries only. Geometry optimisations and dynamics leave this
  region quickly; excited-state optimisations with these models are not reliable. For geometry optimisation use
  `cis-mace-paper-noneq-s*`, and check important structures and energies against reference calculations: in the paper,
  S1 optimisations with the models alone met the success criteria for 69 of 300 test molecules with S0 from `mace-s0-paper-noneq`
  and for 44 with S0 from CIS-MACE itself.
- The reference method, TD-ωB97X-D, is a single-reference method: near conical intersections, for doubly excited states and in other
  regions of strong multireference character the targets themselves are outside its scope.
- Accuracy decreases for molecules much larger than the training molecules, in particular for long conjugated systems.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests run on the CPU in under a minute: invariance and equivariance under rotations, translations and atom order, gradients against
finite differences, one epoch of training on synthetic data, and the values of the released weights for the example molecules
(`tests/reference_*.json`, computed with the implementation used for the paper).

## Repository layout

```
cismace/
  model.py          CISMACE: MACE features → effective Fock matrix and integrals → CIS → properties
  encoder.py        MACE blocks (e3nn or cuEquivariance)
  hamiltonian.py    effective Fock matrix (extended Hückel + learned blocks), two-electron integrals, singlet/triplet CIS
  properties.py     dipoles, spin–orbit couplings, ground-state dipole
  linalg.py         eigensolvers with stable backward passes
  graph.py          batches of molecules
  predict.py        cismace.predict
  calculator.py     ASE calculator
  pretrained.py     loading and saving weights
  training/         data, loss and training loop
  cli.py            cismace-predict, cismace-train
configs/            settings of the paper (equilibrium and off-equilibrium training data)
weights/            released weights (CIS-MACE and S0-only MACE)
examples/           example molecules and scripts
docs/               training data format
tests/
```

## Citation

```bibtex
@article{hagai2026cismace,
  title   = {{CIS-MACE}: An Excited-State Machine-Learning Potential with an Explicit Electronic-State Representation},
  author  = {Hagai, Masaya and Fujimoto, Kazuhiro J. and Yanai, Takeshi},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15012995/v2},
  note    = {Preprint}
}
```

Please also cite MACE (Batatia et al., NeurIPS 2022) and QCDGE (the source of the molecules and geometries).

## License

MIT (code and weights); see `LICENSE`.
