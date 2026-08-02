"""B5a: Inverse-distance weighting reconstruction.

At every grid point query (x, y, z), compute distances to the k=8 nearest
sensors (k-d tree), weight by d^{-p} with p=2, and blend the sensor (u, v, w)
vectors. No training required.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from ._common import load_task5, query_axes, run_classical


def _predict(sample: dict, k: int = 8, power: float = 2.0,
             eps: float = 1e-6) -> torch.Tensor:
    Z, Y, X = sample["field"].shape[-3:]
    pos = sample["sensor_pos"].numpy()          # (n_s, 3) in metres (x, y, z)
    vals = sample["sensor_vals"].numpy()        # (n_s, 3)
    k_eff = min(k, pos.shape[0])
    tree = cKDTree(pos)

    # Query grid in metres, on the same lattice coordinates the sensor
    # positions were read from; arange(Z) * dz sat z0 (~15 m) below them.
    zs, ys, xs = query_axes(sample)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    queries = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    d, idx = tree.query(queries, k=k_eff)
    if k_eff == 1:
        d = d[:, None]; idx = idx[:, None]
    w = 1.0 / (d ** power + eps)                        # (N, k)
    w_sum = w.sum(axis=1, keepdims=True).clip(min=eps)
    neigh_vals = vals[idx]                              # (N, k, 3)
    pred_flat = (neigh_vals * w[..., None]).sum(axis=1) / w_sum
    pred = pred_flat.reshape(Z, Y, X, 3).transpose(3, 0, 1, 2)
    # Solid cells are masked centrally in _common.apply_fluid_mask so every
    # baseline family is scored on the same support.
    return torch.from_numpy(pred.astype(np.float32))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    np.random.seed(seed)
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    k = int(cfg.get("k", 8)); power = float(cfg.get("power", 2.0))

    def predict(sample):
        return _predict(sample, k=k, power=power)

    return run_classical(ds, splits, predict, baseline_name="idw",
                         out_dir=out_dir, cfg=cfg)
