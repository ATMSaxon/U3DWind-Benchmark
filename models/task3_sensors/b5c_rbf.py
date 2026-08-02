"""B5c: Thin-plate-spline RBF interpolation.

For each velocity component we fit a thin-plate-spline radial basis function
to the sensor locations and evaluate it on the full grid. We restrict the
evaluation to a voxel subsample when the grid would be too large, then
tri-linearly upsample back to the LAAT grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RBFInterpolator

from ._common import load_task5, query_axes, run_classical


def _predict(sample: dict, kernel: str = "thin_plate_spline",
             smoothing: float = 0.0, eval_stride: int = 2) -> torch.Tensor:
    Z, Y, X = sample["field"].shape[-3:]
    pos = sample["sensor_pos"].numpy()
    vals = sample["sensor_vals"].numpy()
    n_s = pos.shape[0]
    # Build coarse grid, spanning the real lattice extent (see query_axes).
    az, ay, ax = query_axes(sample)
    sz = max(1, Z // eval_stride); sy = max(1, Y // eval_stride); sx = max(1, X // eval_stride)
    zs = np.linspace(float(az[0]), float(az[-1]), sz, dtype=np.float32)
    ys = np.linspace(float(ay[0]), float(ay[-1]), sy, dtype=np.float32)
    xs = np.linspace(float(ax[0]), float(ax[-1]), sx, dtype=np.float32)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    queries = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    # Neighbours must be <= n_s - 1
    neigh = max(8, min(n_s, 50))
    preds = np.zeros((3, sz, sy, sx), dtype=np.float32)
    for c in range(3):
        try:
            rbf = RBFInterpolator(pos, vals[:, c], kernel=kernel,
                                  smoothing=smoothing, neighbors=min(neigh, n_s))
            preds[c] = rbf(queries).reshape(sz, sy, sx)
        except Exception:
            # fall back to nearest if RBF fails (singular system)
            from scipy.spatial import cKDTree
            tree = cKDTree(pos)
            _, idx = tree.query(queries, k=1)
            preds[c] = vals[idx, c].reshape(sz, sy, sx)

    # Upsample to LAAT grid with trilinear
    t = torch.from_numpy(preds).unsqueeze(0)          # (1, 3, sz, sy, sx)
    t = torch.nn.functional.interpolate(t, size=(Z, Y, X), mode="trilinear",
                                        align_corners=True)
    pred = t.squeeze(0).numpy()
    # Solid cells are masked centrally in _common.apply_fluid_mask.
    return torch.from_numpy(pred.astype(np.float32))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    np.random.seed(seed)
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    kernel = str(cfg.get("kernel", "thin_plate_spline"))
    smoothing = float(cfg.get("smoothing", 0.0))
    stride = int(cfg.get("eval_stride", 2))

    def predict(sample):
        return _predict(sample, kernel=kernel, smoothing=smoothing, eval_stride=stride)

    return run_classical(ds, splits, predict, baseline_name="rbf_tps",
                         out_dir=out_dir, cfg=cfg)
