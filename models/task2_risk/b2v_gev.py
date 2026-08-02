"""B2v: Generalised Extreme-Value (GEV) peaks-over-threshold tail-risk baseline.

Fit a Generalised Pareto distribution (GPD) to per-waypoint horizontal wind
speeds that exceed a high threshold (90th pct of the training data). Score
each test trajectory by its tail exceedance probability:
    P(max horiz wind > u_danger)
under the fitted GPD. Provides a statistical extreme-value benchmark that
requires no ML.

T2-10/H5: the GPD itself was already fitted on train, but the final
min-max rescaling of the tail probabilities was computed from the TEST
scores, so the held-out split still set the baseline's operating range. Both
the GPD and the rescaling are now fitted on train and applied unchanged to
test, with the test scores clipped into the train range.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary


def _fit_gpd(excesses: np.ndarray) -> tuple[float, float]:
    """Method-of-moments estimator for (shape xi, scale sigma) of GPD."""
    if len(excesses) < 5:
        return 0.0, 1.0
    m = float(excesses.mean())
    s2 = float(excesses.var())
    if s2 <= 1e-6:
        return 0.0, max(m, 1e-3)
    xi = 0.5 * (1.0 - m ** 2 / s2)
    sigma = 0.5 * m * (1.0 + m ** 2 / s2)
    xi = float(np.clip(xi, -0.4, 0.8))
    sigma = float(max(sigma, 1e-3))
    return xi, sigma


def _tail_prob(u_max: float, u_thr: float, xi: float, sigma: float) -> float:
    if u_max <= u_thr:
        return 0.0
    x = (u_max - u_thr) / sigma
    if abs(xi) < 1e-6:
        return float(np.exp(-x))
    val = 1.0 + xi * x
    if val <= 0:
        return 0.0
    return float(val ** (-1.0 / xi))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    tr = ds.stacked_arrays(splits["train"]); te = ds.stacked_arrays(splits["test"])
    wind_tr = tr["wind_along_path"] * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
    wind_te = te["wind_along_path"] * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
    horiz_tr = np.linalg.norm(wind_tr[..., :2], axis=-1).reshape(-1)
    u_thr = float(np.quantile(horiz_tr, cfg.get("pot_quantile", 0.9)))
    u_danger = float(cfg.get("u_danger_mps", 15.0))
    excesses = horiz_tr[horiz_tr > u_thr] - u_thr
    xi, sigma = _fit_gpd(excesses)

    def _raw_scores(wind_pack: np.ndarray) -> np.ndarray:
        horiz = np.linalg.norm(wind_pack[..., :2], axis=-1)
        u_max = horiz.max(axis=1)
        return np.clip(np.array([_tail_prob(float(u), u_thr, xi, sigma) * (u > u_thr)
                                 + float(u > u_danger) * 0.5 for u in u_max]), 0.0, 1.0)

    # Rescaling range fitted on TRAIN only.
    raw_tr = _raw_scores(wind_tr)
    lo = float(raw_tr.min()) if len(raw_tr) else 0.0
    hi = float(raw_tr.max()) if len(raw_tr) else 1.0
    span = hi - lo

    t0 = time.time()
    raw = _raw_scores(wind_te)
    inf_time = (time.time() - t0) / max(1, len(raw))
    scores = np.clip((raw - lo) / (span + 1e-9), 0.0, 1.0) if span > 1e-9 else raw
    m = report(te["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "gev", "u_thr_mps": u_thr, "u_danger_mps": u_danger,
              "gpd_xi": xi, "gpd_sigma": sigma,
              "calibration_split": "train",
              "calib_score_lo": lo, "calib_score_hi": hi,
              "n_calib": int(len(raw_tr)),
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
