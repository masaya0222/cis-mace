"""Training loop of the paper: AdamW, linear warm-up, ReduceLROnPlateau on the validation score, EMA of the weights,
early stopping, and skipping of batches whose gradient norm jumps far above the recent median.

    cismace-train configs/cis-mace-paper.yaml --set training.seed=1 out=runs/cis-mace-s1
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..model import CISMACE
from ..pretrained import save_model
from .data import S0_ELEMENTS, TrainingData
from .loss import LossWeights, PaperLoss

DEFAULTS = {
    "data": {"singlets": None, "triplets": None, "triplet_gradients": None, "ground_state": None, "n_train": 45000, "limit": 0},
    "model": {"n_states": 10, "window": [16, 16], "channels": 128, "n_layers": 2, "cutoff": 5.0, "n_rbf": 20, "norm_eps": 1.0,
              "eig_eps": 1.0e-3, "eht_scale": 0.25, "cueq": True},
    "loss": {**{k: getattr(LossWeights, k) for k in LossWeights.__dataclass_fields__}, "gradient_states": 3, "scale_states": 3,
             "excited_dipole_scale": 0.65},
    "training": {"seed": 0, "batch_size": 100, "accumulate": 1, "eval_batch_size": 25, "lr": 2.0e-3, "weight_decay": 0.0, "warmup_steps": 1350,
                 "lr_factor": 0.5, "lr_patience": 10, "patience": 40, "min_lr": 1.0e-6, "max_epochs": 300, "max_hours": 400.0,
                 "ema": 0.999, "clip": 10.0, "skip_spike": 20.0, "fp32": True, "step_log": False, "test": True, "device": "cuda"},
    "out": "runs/cis-mace",
}


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        user = yaml.safe_load(Path(path).read_text()) or {}
        for k, v in user.items():
            if isinstance(v, dict):
                unknown = set(v) - set(cfg[k])
                if unknown:
                    raise KeyError(f"unknown keys in {k}: {sorted(unknown)}")
                cfg[k].update(v)
            else:
                cfg[k] = v
    for item in overrides:
        key, value = item.split("=", 1)
        *head, last = key.split(".")
        node = cfg
        for h in head:
            node = node[h]
        if last not in node:
            raise KeyError(f"unknown key {key}")
        node[last] = yaml.safe_load(value)
    return cfg


def forward_with_grad(model, data, mol, n_grad, create_graph):
    """Outputs and the gradients (eV/Å) of the excitation energies of S1..S_G and T1..T_G and of the S0 energy."""
    g = data.graph(mol)
    g.r = g.r.detach().requires_grad_(True)
    out = model(g)
    grad = lambda e: torch.autograd.grad(e.sum(), g.r, create_graph=create_graph, retain_graph=True)[0]
    gS = torch.stack([grad(out["singlet_energy"][:, k]) for k in range(n_grad)], 1)
    g0 = grad(out["energy_s0_residual"])
    gT = torch.stack([grad(out["triplet_energy"][:, k]) for k in range(n_grad)], 1)
    return out, dict(S=gS, T=gT, S0=g0)


def build_model(cfg, scales, s0_reference, device):
    m = dict(cfg["model"])
    cueq = m.pop("cueq")
    return CISMACE(**m, cueq=cueq, energy_shift=scales["energy_shift"], energy_scale=scales["energy_scale"],
                   dipole_scale=scales["dipole"], s0_reference=dict(zip(S0_ELEMENTS, map(float, s0_reference)))).to(device)


def train(cfg):
    T, L = cfg["training"], cfg["loss"]
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(T["seed"])
    torch.backends.cuda.matmul.allow_tf32 = not T["fp32"]
    device = torch.device(T["device"])
    D = cfg["data"]
    data = TrainingData(D["singlets"], D["triplets"], D["triplet_gradients"], D["ground_state"], device, n_states=cfg["model"]["n_states"],
                        n_train=D["n_train"], limit=D["limit"], cutoff=cfg["model"]["cutoff"], excited_dipole_scale=L["excited_dipole_scale"])
    scales = data.scales(L["scale_states"])
    weights = LossWeights(**{k: L[k] for k in LossWeights.__dataclass_fields__})
    loss_fn = PaperLoss(data, weights, scales, L["gradient_states"])
    model = build_model(cfg, scales, data.s0_reference, device)
    ema = build_model(cfg, scales, data.s0_reference, device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=T["lr_factor"], patience=T["lr_patience"])
    train_idx, vi = data.train_idx, data.split["val"]
    (out_dir / "scales.json").write_text(json.dumps(scales, indent=1))
    print(f"{sum(p.numel() for p in model.parameters())} parameters, {len(train_idx)} training and {len(vi)} validation molecules; "
          f"energy shift {scales['energy_shift']:.4g} scale {scales['energy_scale']:.4g} eV", flush=True)
    log = open(out_dir / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "seconds", "lr", "train_loss", "val_score", "val_state", "val_pair", "val_grad", "val_trip", "val_tgrad", "val_s0",
                     "val_s1_mae_ev", "skipped"])
    slog = None
    if T["step_log"]:
        slog_f = open(out_dir / "steps.csv", "w", newline="")
        slog = csv.writer(slog_f)
        slog.writerow(["epoch", "batch", "loss", "gnorm", "state", "pair", "ground"])
    best, bad, step, t0, g_hist, n_batch = float("inf"), 0, 0, time.time(), [], 0
    for epoch in range(1, T["max_epochs"] + 1):
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        total, used, skipped = torch.zeros((), device=device), 0, 0
        for k in range(0, len(perm), T["batch_size"]):
            mol = perm[k:k + T["batch_size"]]
            opt.zero_grad(set_to_none=True)
            loss, parts = torch.zeros((), device=device), {}
            for piece in (mol.chunk(T["accumulate"]) if T["accumulate"] > 1 else (mol,)):   # gradient accumulation for smaller GPUs
                w_piece = len(piece) / len(mol)
                out, grads = forward_with_grad(model, data, piece, L["gradient_states"], True)
                lp, pp = loss_fn.training_loss(out, grads, piece)
                (lp * w_piece).backward() if T["accumulate"] > 1 else lp.backward()
                loss = loss + lp.detach() * w_piece
                for key, v in pp.items():
                    parts[key] = parts.get(key, 0.0) + v * w_piece
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"])
            n_batch += 1
            if slog is not None:
                slog.writerow([epoch, n_batch] + [f"{float(x):.6g}" for x in (loss, gnorm, parts["state"], parts["pair"], parts["ground"])])
            if T["skip_spike"]:
                gn = float(gnorm)
                spike = len(g_hist) >= 50 and gn > T["skip_spike"] * float(np.median(g_hist))
                g_hist = (g_hist + [gn])[-200:]
                if spike:
                    skipped += 1
                    continue
            if not torch.isfinite(loss + gnorm):
                skipped += 1
                continue
            if T["warmup_steps"] and step <= T["warmup_steps"]:
                for g_ in opt.param_groups:
                    g_["lr"] = T["lr"] * min(1.0, (step + 1) / T["warmup_steps"])
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1 - T["ema"])
            total += loss * len(mol)
            used += len(mol)
            step += 1
        v = validate(ema, data, loss_fn, vi, T["eval_batch_size"], L)
        score = v["state"] + weights.gradient * v["grad"] + weights.triplet_gradient * v["tgrad"] + v["trip"] + v["s0"]
        sched.step(score)
        lr = opt.param_groups[0]["lr"]
        writer.writerow([epoch, round(time.time() - t0, 1), lr, float(total) / max(used, 1), score, v["state"], v["pair"], v["grad"], v["trip"],
                         v["tgrad"], v["s0"], v["s1_mae"], skipped])
        log.flush()
        if slog is not None:
            slog_f.flush()
        print(f"epoch {epoch:4d}  {time.time() - t0:7.0f} s  lr {lr:.1e}  train {float(total) / max(used, 1):.5f}  val score {score:.5f} "
              f"(state {v['state']:.5f} grad {v['grad']:.5f} triplets {v['trip']:.5f} T grad {v['tgrad']:.5f} S0 {v['s0']:.5f})  "
              f"S1 MAE {v['s1_mae']:.4f} eV  skipped {skipped}", flush=True)
        if score < best * (1 - 1e-4):
            best, bad = score, 0
            torch.save(ema.state_dict(), out_dir / "best_state.pt")
        else:
            bad += 1
        if bad >= T["patience"] or lr < T["min_lr"] or time.time() - t0 > T["max_hours"] * 3600:
            break
    log.close()
    ema.load_state_dict(torch.load(out_dir / "best_state.pt", map_location=device, weights_only=True))
    save_model(ema.eval(), out_dir / "model.pt", metadata=dict(epochs=epoch, best_validation_score=best, hours=(time.time() - t0) / 3600,
                                                              seed=T["seed"], training_molecules=len(train_idx)))
    if T["test"]:
        metrics = evaluate(ema, data, data.split["test"], T["eval_batch_size"])
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
        print("test MAE: " + ", ".join(f"{k} {v:.4g}" for k, v in metrics.items() if k.endswith("mae")), flush=True)
    return out_dir / "model.pt"


def validate(ema, data, loss_fn, vi, eval_batch, L):
    acc = dict(trip=0.0, grad=0.0, tgrad=0.0, s0=0.0)
    outs = []
    for k in range(0, len(vi), eval_batch):
        part = vi[k:k + eval_batch]
        out, grads = forward_with_grad(ema, data, part, L["gradient_states"], False)
        out = {key: v.detach() for key, v in out.items()}
        grads = {key: v.detach() for key, v in grads.items()}
        with torch.no_grad():
            p = loss_fn.validation_parts(out, grads, part)
        for key in acc:
            acc[key] += p[key] * len(part) / len(vi)
        outs.append(out)
    val = {key: torch.cat([o[key] for o in outs]) for key in outs[0]}
    with torch.no_grad():
        state, pair, _ = loss_fn.validation_state(val, vi)
    acc.update(state=float(state), pair=float(pair), s1_mae=float((val["singlet_energy"][:, 0] - data.E[vi, 0]).abs().mean()))
    return acc


def evaluate(model, data, idx, eval_batch):
    """Mean absolute errors on a split: energies (eV), excitation-energy and S0 gradients (eV/Å, S1–S3, T1–T3), S0 energy (eV)."""
    K = data.K
    res = {k: [] for k in ("S", "T", "e0", "gS", "gT", "g0")}
    for k in range(0, len(idx), eval_batch):
        part = idx[k:k + eval_batch]
        out, grads = forward_with_grad(model, data, part, 3, False)
        ai = data.atom_index(part)
        res["S"].append((out["singlet_energy"].detach() - data.E[part]).abs())
        ok = (data.T[part] > 0).float()
        res["T"].append(torch.where(ok > 0, (out["triplet_energy"].detach() - data.T[part]).abs(), torch.nan))
        res["e0"].append(torch.where(data.E0_ok[part] > 0, (out["energy_s0_residual"].detach() - data.E0[part]).abs(), torch.nan))
        res["gS"].append((grads["S"] - data.grad[ai][:, :3]).abs().mean((1, 2)))
        tg = torch.where(data.gradT_ok[ai][:, None, None] > 0, (grads["T"] - data.gradT[ai][:, :3]).abs(), torch.nan)
        res["gT"].append(tg.mean((1, 2)))
        res["g0"].append(torch.where(data.G0_ok[ai][:, None] > 0, (grads["S0"] - data.G0[ai]).abs(), torch.nan).mean(1))
    cat = {k: torch.cat(v) for k, v in res.items()}
    m = {f"S{n + 1}_energy_mae": float(cat["S"][:, n].mean()) for n in range(K)}
    m.update({f"T{n + 1}_energy_mae": float(cat["T"][:, n].nanmean()) for n in range(K)})
    m.update(S0_energy_mae=float(cat["e0"].nanmean()), S1_S3_gradient_mae=float(cat["gS"].mean()), T1_T3_gradient_mae=float(cat["gT"].nanmean()),
             S0_gradient_mae=float(cat["g0"].nanmean()), molecules=len(idx))
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cismace-train", description="Train CIS-MACE (settings of the paper by default).")
    ap.add_argument("config", nargs="?", help="YAML file (keys as in configs/cis-mace-paper.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides, e.g. training.seed=1 out=runs/s1")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    missing = [k for k in ("singlets", "triplets", "triplet_gradients", "ground_state") if not cfg["data"][k]]
    if missing:
        raise SystemExit(f"data files not given: {', '.join('data.' + k for k in missing)}")
    train(cfg)


if __name__ == "__main__":
    main()
