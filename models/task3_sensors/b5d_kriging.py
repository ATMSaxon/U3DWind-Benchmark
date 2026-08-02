"""B5d: 3D ordinary kriging with a Matern-5/2 variogram.

Per velocity component we fit a length scale to the sensor sample variogram,
then solve the kriging linear system at each query point. To keep cost
manageable on 1024-sensor / O(1e6)-voxel grids we:
    (i)  downsample to a coarse evaluation grid (stride ``eval_stride``)
    (ii) restrict each query to the ``k_nearest`` sensors
    (iii) trilinearly upsample the coarse field back to the LAAT grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from ._common import load_task5, query_axes, run_classical


def _matern52(d: np.ndarray, ell: float, sigma2: float) -> np.ndarray:
    r = np.sqrt(5.0) * d / max(ell, 1e-6)
    return sigma2 * (1.0 + r + (r ** 2) / 3.0) * np.exp(-r)


def _fit_lengthscale(pos: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Crude: length scale = median pairwise distance; variance = var(v)."""
    n = pos.shape[0]
    m = min(n, 128)
    idx = np.random.default_rng(0).choice(n, size=m, replace=False)
    P = pos[idx]
    D = np.sqrt(((P[:, None] - P[None, :]) ** 2).sum(-1))
    tri = D[np.triu_indices_from(D, k=1)]
    ell = float(np.median(tri)) if tri.size else 50.0
    sigma2 = float(np.var(v)) + 1e-6
    return max(ell, 5.0), sigma2


def _predict(sample: dict, k_nearest: int = 32, eval_stride: int = 2,
             nugget: float = 1e-3) -> torch.Tensor:
    Z, Y, X = sample["field"].shape[-3:]
    pos = sample["sensor_pos"].numpy()
    vals = sample["sensor_vals"].numpy()
    n_s = pos.shape[0]
    k = min(k_nearest, n_s)
    tree = cKDTree(pos)

    # Coarse query grid spanning the real lattice extent (see query_axes).
    az, ay, ax = query_axes(sample)
    sz = max(1, Z // eval_stride); sy = max(1, Y // eval_stride); sx = max(1, X // eval_stride)
    zs = np.linspace(float(az[0]), float(az[-1]), sz, dtype=np.float32)
    ys = np.linspace(float(ay[0]), float(ay[-1]), sy, dtype=np.float32)
    xs = np.linspace(float(ax[0]), float(ax[-1]), sx, dtype=np.float32)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    queries = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    dists, idx = tree.query(queries, k=k)
    if k == 1:
        dists = dists[:, None]; idx = idx[:, None]

    preds = np.zeros((3, queries.shape[0]), dtype=np.float32)
    for c in range(3):
        ell, sig2 = _fit_lengthscale(pos, vals[:, c])
        for q in range(queries.shape[0]):
            nbr_pos = pos[idx[q]]
            nbr_val = vals[idx[q], c]
            Dn = np.sqrt(((nbr_pos[:, None] - nbr_pos[None, :]) ** 2).sum(-1))
            Kn = _matern52(Dn, ell, sig2) + nugget * np.eye(k, dtype=np.float32)
            kvec = _matern52(dists[q], ell, sig2)
            try:
                w = np.linalg.solve(Kn, kvec)
            except np.linalg.LinAlgError:
                w = np.ones(k, dtype=np.float32) / k
            preds[c, q] = float(w @ nbr_val)

    coarse = preds.reshape(3, sz, sy, sx)
    t = torch.from_numpy(coarse).unsqueeze(0)
    t = torch.nn.functional.interpolate(t, size=(Z, Y, X), mode="trilinear",
                                        align_corners=True)
    pred = t.squeeze(0).numpy()
    # Solid cells are masked centrally in _common.apply_fluid_mask.
    return torch.from_numpy(pred.astype(np.float32))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    np.random.seed(seed)
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    k = int(cfg.get("k_nearest", 32))
    stride = int(cfg.get("eval_stride", 2))
    nugget = float(cfg.get("nugget", 1e-3))

    def predict(sample):
        return _predict(sample, k_nearest=k, eval_stride=stride, nugget=nugget)

    return run_classical(ds, splits, predict, baseline_name="kriging_matern52",
                         out_dir=out_dir, cfg=cfg)
