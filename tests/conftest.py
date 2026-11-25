from pathlib import Path

import numpy as np
import pytest
import torch
from ase.io import read

from cismace.model import CISMACE

ROOT = Path(__file__).resolve().parents[1]
MOLECULES = ROOT / "examples" / "molecules"


def small_model(**kw):
    """A small randomly initialised model in float64 on the CPU (e3nn), for tests of the machinery."""
    torch.manual_seed(0)
    cfg = dict(n_states=3, window=(4, 4), channels=16, n_layers=2, cutoff=5.0, energy_shift=6.0, energy_scale=1.4, dipole_scale=2.6,
               s0_reference={1: -16.6, 6: -1036.0, 7: -1489.0, 8: -2046.1, 9: -2716.2})
    cfg.update(kw)
    return CISMACE(**cfg).double().eval()


def random_rotation(seed):
    q = np.random.default_rng(seed).normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


@pytest.fixture(scope="session")
def benzaldehyde():
    return read(MOLECULES / "benzaldehyde.xyz")


@pytest.fixture(scope="session")
def example_molecules():
    return {p.stem: read(p) for p in sorted(MOLECULES.glob("*.xyz"))}
