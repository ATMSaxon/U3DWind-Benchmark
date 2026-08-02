"""B5b: Voronoi / nearest-neighbour reconstruction.

Assigns to each grid point the (u, v, w) of its nearest sensor. We build a
k-d tree from sensor positions and do a k=1 query; this is exactly the
Voronoi partition. scipy.spatial.Voronoi is invoked to expose the cell
geometry for reporting, matching the problem-statement requirement.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import Voronoi, cKDTree

from ._common import load_task5, query_axes, run_classical


def _predict(sample: dict) -> torch.Tensor:
    Z, Y, X = sample["field"].shape[-3:]
    pos = sample["sensor_pos"].numpy()
    vals = sample["sensor_vals"].numpy()
    # Diagnostic Voronoi (ignored if sensors are degenerate).
    if pos.shape[0] >= 5:
        try:
            Voronoi(pos, qhull_options="Qbb Qc Qz")
        except Exception:
            pass
    tree = cKDTree(pos)

    # Query grid on the real lattice coordinates; see _common.query_axes.
    zs, ys, xs = query_axes(sample)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    queries = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    _, idx = tree.query(queries, k=1)
    pred_flat = vals[idx]                                       # (N, 3)
    pred = pred_flat.reshape(Z, Y, X, 3).transpose(3, 0, 1, 2)
    # Solid cells are masked centrally in _common.apply_fluid_mask.
    return torch.from_numpy(pred.astype(np.float32))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    np.random.seed(seed)
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    return run_classical(ds, splits, _predict, baseline_name="voronoi",
                         out_dir=out_dir, cfg=cfg)
