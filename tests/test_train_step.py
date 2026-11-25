"""One epoch of the training loop on synthetic data in the documented format (docs/data_format.md), on the CPU."""
import numpy as np
import torch

import cismace
from cismace.training.trainer import load_config, train


def synthetic_data(directory, molecules, K=3, seed=0):
    rng = np.random.default_rng(seed)
    n = len(molecules)
    Z = np.concatenate([m.get_atomic_numbers() for m in molecules]).astype(np.int8)
    R = np.concatenate([m.get_positions() for m in molecules]).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum([len(m) for m in molecules])])
    atoms = offsets[-1]
    index = np.array([f"mol{k}" for k in range(n)])
    subset = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    vec = lambda *shape: rng.normal(size=shape + (3,))
    sym = lambda a: (a + a.swapaxes(1, 2)) / 2
    np.savez(directory / "singlets.npz", index=index, Z=Z, R=R, offsets=offsets, subset=subset, split_pos=np.arange(n),
             e_ev=np.sort(rng.uniform(3, 8, (n, K)), 1), tdm=vec(n, K) * 0.3, mu0=vec(n) * 0.8, mu_relaxed=vec(n, K),
             dcas=sym(vec(n, K, K)) * 0.4, dqr=sym(vec(n, K, K)) * 0.4, near_pole=np.zeros((n, K, K), bool),
             grad=vec(atoms, K + 1) * 0.02, deg_S=np.zeros((n, K), bool))
    np.savez(directory / "triplets.npz", index=index, e_T=np.sort(rng.uniform(2, 7, (n, K)), 1), mu0_T=vec(n) * 0.8,
             dcas_T=sym(vec(n, K, K)) * 0.4, dqr_T=sym(vec(n, K, K)) * 0.4, pole_T=np.zeros((n, K, K), bool),
             soc_st=vec(n, K, K + 1) * 5, sig_ok=np.ones((n, K), bool), deg_T=np.zeros((n, K), bool), label_ok_T=np.ones(n, bool))
    np.savez(directory / "triplet_gradients.npz", index=index, grad_T=vec(atoms, K) * 0.02, has=np.ones(n, bool))
    counts = {z: np.array([(m.get_atomic_numbers() == z).sum() for m in molecules]) for z in (1, 6, 7, 8, 9)}
    e0 = sum(c * v for c, v in zip(counts.values(), (-16.6, -1036.0, -1489.0, -2046.1, -2716.2))) + rng.normal(size=n)
    np.savez(directory / "ground_state.npz", index=index, e0_ev=e0, g0=vec(atoms).astype(np.float32) * 0.1, ok=np.ones(n, bool))


def test_one_epoch(tmp_path, example_molecules):
    rng = np.random.default_rng(1)
    mols = []
    for m in example_molecules.values():                                       # two rattled copies of each example molecule
        for _ in range(2):
            x = m.copy()
            x.positions += rng.normal(scale=0.02, size=x.positions.shape)
            mols.append(x)
    synthetic_data(tmp_path, mols)
    overrides = [f"data.{k}={tmp_path / (k + '.npz')}" for k in ("singlets", "triplets", "triplet_gradients", "ground_state")]
    overrides += ["data.n_train=0", "model.n_states=3", "model.window=[4, 4]", "model.channels=16", "model.cueq=false",
                  "training.device=cpu", "training.max_epochs=1", "training.batch_size=2", "training.eval_batch_size=2",
                  "training.warmup_steps=0", f"out={tmp_path / 'run'}"]
    torch.manual_seed(0)
    path = train(load_config(None, overrides))
    model = cismace.load_model(path, device="cpu", cueq=False)
    res = cismace.predict(model, mols[:2])
    assert np.isfinite(res[0]["singlet_energy"]).all()
    log = (tmp_path / "run" / "log.csv").read_text().splitlines()
    assert len(log) == 2 and all(np.isfinite(float(x)) for x in log[1].split(",")[3:12])
