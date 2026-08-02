"""b5d: Wind-blind MLP per ground cell.

Per-cell regressor on geometric features only: relative source-receiver
vector, source-receiver range, slab building density, source altitude,
log distance. No wind input. The ``delta`` map is identically zero.

Network is a 3-layer MLP with 64 hidden units; trains on the ground SPL
across the train split and evaluates per cell.

Feature construction and target reading are kept in separate functions on
purpose: the label array is only ever touched while assembling the training
set, never inside the timed prediction path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.task5_acoustic import DEFAULT_SRC_Z_RR
from models.task5_noise._common import load_task5, evaluate_on_split, save_summary


def _features(sample: dict, src_z_m: float):
    """Per-cell geometric features (N_cell, 6) plus the (Y, X) grid shape.

    Reads only the inputs a user has (fluid mask, source position, cell size).
    """
    fluid = np.asarray(sample["fluid"])
    Y, X = fluid.shape[-2], fluid.shape[-1]
    dx = float(sample["dx"])
    sx, sy = float(sample["src_xy"][0]), float(sample["src_xy"][1])
    x_axis = (np.arange(X) + 0.5) * dx
    y_axis = (np.arange(Y) + 0.5) * dx
    xx, yy = np.meshgrid(x_axis, y_axis)
    dxg = ((xx - sx) / 1000.0).astype(np.float32)
    dyg = ((yy - sy) / 1000.0).astype(np.float32)
    rg = np.sqrt(dxg ** 2 + dyg ** 2 + (src_z_m / 1000.0) ** 2)
    log_r = np.log10(np.maximum(rg, 1e-3))
    slab_solid = (1.0 - fluid).mean(axis=0).astype(np.float32)
    src_z_norm = np.full_like(dxg, src_z_m / 200.0)
    feat = np.stack([dxg, dyg, rg, log_r, slab_solid, src_z_norm], axis=-1)
    return feat.reshape(-1, feat.shape[-1]), (Y, X)


def _targets(sample: dict) -> np.ndarray:
    """Flattened training target. Training-only: never called from ``_pred``."""
    return np.asarray(sample["spl_dba"]).reshape(-1).astype(np.float32)


class _MLP(nn.Module):
    def __init__(self, in_dim: int = 6, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    src_z_m = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    epochs = int(cfg.get("epochs", 8))
    batch_cells = int(cfg.get("batch_cells", 4096))
    lr = float(cfg.get("lr", 1e-3))

    # Subsample cells per training sample so the cell-level dataset stays
    # tractable on CPU. With Y * X = 384 * 384 = 147 k cells per source
    # and ~ 175 train sources, holding all 25 M cells defeats the MLP point.
    n_per_sample = int(cfg.get("cells_per_sample", 4096))
    rng = np.random.default_rng(seed)
    train_X, train_y = [], []
    for i in sp["train"]:
        s = ds[i]
        x, _ = _features(s, src_z_m)
        y = _targets(s)
        if x.shape[0] > n_per_sample:
            idx = rng.choice(x.shape[0], n_per_sample, replace=False)
            x = x[idx]; y = y[idx]
        train_X.append(x); train_y.append(y)
    if not train_X:
        train_X = [np.zeros((1, 6), dtype=np.float32)]
        train_y = [np.zeros((1,), dtype=np.float32)]
    X = torch.from_numpy(np.concatenate(train_X, axis=0))
    Y = torch.from_numpy(np.concatenate(train_y, axis=0))
    mu, sigma = X.mean(0), X.std(0).clamp_min(1e-3)
    X_norm = (X - mu) / sigma
    target_mu = Y.mean(); target_sd = Y.std().clamp_min(1.0)

    model = _MLP()
    opt = optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    for _ in range(epochs):
        idx = torch.randperm(n)
        for s in range(0, n, batch_cells):
            sel = idx[s:s + batch_cells]
            pred = model(X_norm[sel]) * target_sd + target_mu
            loss = (pred - Y[sel]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()

    def _pred(sample):
        feat, (Y_, X_) = _features(sample, src_z_m)
        with torch.no_grad():
            xt = (torch.from_numpy(feat) - mu) / sigma
            yp = (model(xt) * target_sd + target_mu).numpy()
        spl = yp.reshape(Y_, X_).astype(np.float32)
        delta = np.zeros_like(spl)
        return spl, delta

    summary = evaluate_on_split(ds, sp["test"], _pred)
    summary.update({"baseline": "mlp_blind", "wind_aware": False,
                     "is_reference": False, "epochs": epochs})
    save_summary(Path(out_dir), summary)
    return summary
