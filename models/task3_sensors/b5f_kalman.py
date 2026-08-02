"""B5f: Kalman-style static assimilation with a LAAT-derived prior.

Prior:    mean = training-set mean velocity, covariance = POD modes *
          eigenvalues (low-rank approximation of the ensemble covariance).
Likelihood: y = H x + eps, eps ~ N(0, sigma^2 I) at sensor indices.
Posterior mean is the Kalman update
    x_hat = mu + C H^T (H C H^T + sigma^2 I)^{-1} (y - H mu)
with C = Phi diag(lambda) Phi^T.  We never materialise C; we work in
POD-coefficient space where C = diag(lambda).

Posterior is returned on the full LAAT grid.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from data.task3_sensors import DEFAULT_SIGMA_OBS
from ._common import load_task5, eval_sample, apply_fluid_mask, \
    maybe_sensor_efficiency, sweep_summary_fields, save_summary, \
    aggregate_metrics, pod_basis


def _fit_prior(ds, train_ids, n_modes: int):
    # Method of snapshots; see _common.pod_basis for why the direct SVD on the
    # (n, M) snapshot matrix cannot be used on the expanded corpus.
    return pod_basis(ds, train_ids, n_modes)


def _predict_factory(mu: np.ndarray, modes: np.ndarray, lam: np.ndarray,
                     grid_shape, sigma_obs: float):
    Z, Y, X = grid_shape

    def predict(sample):
        idx = sample["sensor_grid_idx"].numpy()
        vals = sample["sensor_vals"].numpy()
        n_s = idx.shape[0]
        rows, meas = [], []
        for c in range(3):
            off = c * (Z * Y * X)
            fi = off + idx[:, 0] * (Y * X) + idx[:, 1] * X + idx[:, 2]
            rows.append(fi); meas.append(vals[:, c])
        rows = np.concatenate(rows); meas = np.concatenate(meas)
        Phi_s = modes[rows]                               # (3*n_s, K)
        y = meas - mu[rows]                               # residual
        # Covariance in sensor space: Phi_s * diag(lam) * Phi_s^T + sigma^2 I
        Lam = lam[:, None]
        # solve (diag(1/lam) + Phi_s^T Phi_s / sigma^2) a = Phi_s^T y / sigma^2
        inv_lam = 1.0 / np.maximum(lam, 1e-6)
        A = np.diag(inv_lam) + (Phi_s.T @ Phi_s) / max(sigma_obs ** 2, 1e-6)
        b = (Phi_s.T @ y) / max(sigma_obs ** 2, 1e-6)
        try:
            a = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            a, *_ = np.linalg.lstsq(A, b, rcond=None)
        rec = mu + modes @ a
        rec = rec.reshape(3, Z, Y, X)
        # Solid cells are masked centrally in _common.apply_fluid_mask.
        return torch.from_numpy(rec.astype(np.float32))

    return predict


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    np.random.seed(seed)
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    n_modes = int(cfg.get("n_modes", 24))
    # The likelihood's sigma has to be the sigma the observations actually
    # carry, otherwise it is an arbitrary ridge parameter rather than a noise
    # level. Default to the generator's value and record any deliberate
    # mismatch so a sensitivity run stays visible in the summary.
    sigma_gen = float(cfg.get("obs_noise_sigma", DEFAULT_SIGMA_OBS))
    sigma_obs = float(cfg.get("sigma_obs", sigma_gen))
    mu, modes, lam = _fit_prior(ds, splits["train"], n_modes=n_modes)
    grid_shape = tuple(ds.payload(splits["test"][0])["field"].shape[-3:])
    predict = _predict_factory(mu, modes, lam, grid_shape, sigma_obs)

    rows_m, timings = [], []
    for i in splits["test"]:
        sample = ds[i]
        t0 = time.time()
        pred = apply_fluid_mask(predict(sample).detach().cpu().float(),
                                sample["fluid"].float())
        timings.append(time.time() - t0)
        rows_m.append(eval_sample(pred, sample))
    agg = aggregate_metrics(rows_m)
    curve, protocol = maybe_sensor_efficiency(ds, splits["test"], predict,
                                              cfg, trained=False)
    summary = {"baseline": "kalman_pod", "n_modes": n_modes,
               "sigma_obs": sigma_obs,
               "sigma_obs_generator": sigma_gen,
               "sigma_obs_matches_generator": bool(
                   abs(sigma_obs - sigma_gen) <= 1e-12),
               "n_test": len(splits["test"]),
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)
