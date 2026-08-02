"""B5e: Gappy POD reconstruction (Everson & Sirovich 1995).

(1) Build POD modes from the training-set ground-truth velocity fields.
(2) At test time, solve a least-squares problem that finds the POD
    coefficients consistent with the sensor measurements
        minimise ||P u(a) - y||^2  where P is the sensor sampling operator
        and u(a) = mean + sum_k a_k * phi_k.
(3) Return u(a_hat) on the full grid.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ._common import load_task5, eval_sample, apply_fluid_mask, \
    maybe_sensor_efficiency, sweep_summary_fields, save_summary, \
    aggregate_metrics, pod_basis


def _fit_pod(ds, train_ids, n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean (M,), modes (M, K)) where M = 3*Z*Y*X."""
    # Method of snapshots; see _common.pod_basis for why the direct SVD on the
    # (n, M) snapshot matrix cannot be used on the expanded corpus.
    mu, modes, _lam = pod_basis(ds, train_ids, n_modes)
    return mu, modes


def _predict_factory(mu: np.ndarray, modes: np.ndarray, grid_shape):
    Z, Y, X = grid_shape
    M = 3 * Z * Y * X

    def predict(sample):
        idx = sample["sensor_grid_idx"].numpy()
        vals = sample["sensor_vals"].numpy()
        n_s = idx.shape[0]
        # flatten-index helper: channel c at (iz, iy, ix)
        flat = np.empty((n_s * 3,), dtype=np.int64)
        meas = np.empty((n_s * 3,), dtype=np.float32)
        for c in range(3):
            off = c * (Z * Y * X)
            fi = off + idx[:, 0] * (Y * X) + idx[:, 1] * X + idx[:, 2]
            flat[c * n_s: (c + 1) * n_s] = fi
            meas[c * n_s: (c + 1) * n_s] = vals[:, c]
        Phi_s = modes[flat]                     # (3*n_s, K)
        y = meas - mu[flat]                     # sensor residual
        # solve Phi_s @ a = y in least squares
        a, *_ = np.linalg.lstsq(Phi_s, y, rcond=None)
        rec = mu + modes @ a                    # (M,)
        rec = rec.reshape(3, Z, Y, X)
        # Solid cells are masked centrally in _common.apply_fluid_mask so the
        # ROM and deep families are scored on identical support.
        return torch.from_numpy(rec.astype(np.float32))

    return predict


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    np.random.seed(seed)
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    n_modes = int(cfg.get("n_modes", 24))
    mu, modes = _fit_pod(ds, splits["train"], n_modes=n_modes)
    grid_shape = tuple(ds.payload(splits["test"][0])["field"].shape[-3:])
    predict = _predict_factory(mu, modes, grid_shape)

    rows, timings = [], []
    for i in splits["test"]:
        sample = ds[i]
        t0 = time.time()
        pred = apply_fluid_mask(predict(sample).detach().cpu().float(),
                                sample["fluid"].float())
        timings.append(time.time() - t0)
        rows.append(eval_sample(pred, sample))
    agg = aggregate_metrics(rows)
    curve, protocol = maybe_sensor_efficiency(ds, splits["test"], predict,
                                              cfg, trained=False)
    summary = {"baseline": "gappy_pod", "n_modes": n_modes,
               "n_test": len(splits["test"]),
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)
