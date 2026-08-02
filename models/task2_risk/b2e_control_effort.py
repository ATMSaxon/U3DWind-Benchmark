"""B2e: Surrogate control-demand score.

Sum of wind-gradient magnitudes along the corridor, i.e.
    score = sum_k |wind[k+1] - wind[k]| / ds_k
which approximates the tilt/thrust commands needed by an LQR controller to
compensate disturbances.

T2-10/H5: the 5th/95th-percentile min-max used to squash the raw effort into
[0, 1] is a fitted scaling, and it used to be fitted on the TEST split. That
lets the held-out inflow directions (IE) or the held-out city (CC) set the
baseline's own operating range, which is the calibration equivalent of
training on the test set. The quantiles are now taken on the train split and
applied unchanged to test.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary


def _score(waypoints: np.ndarray, wind: np.ndarray) -> float:
    ds = np.linalg.norm(np.diff(waypoints, axis=0), axis=1) + 1e-3
    dU = np.linalg.norm(np.diff(wind, axis=0), axis=1)
    return float(np.sum(dU / ds))


def _physical(pack: dict, norm: dict) -> tuple[np.ndarray, np.ndarray]:
    wp = pack["trajectory"] * norm["wp_scale"].numpy() + norm["wp_center"].numpy()
    wind = pack["wind_along_path"] * norm["wind_std"].numpy() + norm["wind_mean"].numpy()
    return wp, wind


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train = ds.stacked_arrays(splits["train"])
    test = ds.stacked_arrays(splits["test"])
    wp_tr, wind_tr = _physical(train, ds._norm)
    wp_te, wind_te = _physical(test, ds._norm)

    # Fit the squashing range on TRAIN only.
    raw_tr = np.array([_score(w, u) for w, u in zip(wp_tr, wind_tr)])
    q_lo_default, q_hi_default = 0.05, 0.95
    q_lo = float(np.quantile(raw_tr, cfg.get("q_lo", q_lo_default))) if len(raw_tr) else 0.0
    q_hi = float(np.quantile(raw_tr, cfg.get("q_hi", q_hi_default))) if len(raw_tr) else 1.0
    denom = max(q_hi - q_lo, 1e-3)

    t0 = time.time()
    raw = np.array([_score(w, u) for w, u in zip(wp_te, wind_te)])
    inf_time = (time.time() - t0) / max(1, len(raw))
    scores = np.clip((raw - q_lo) / denom, 0.0, 1.0)
    m = report(test["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "control_effort",
              "calibration_split": "train",
              "calib_q_lo": q_lo, "calib_q_hi": q_hi,
              "n_calib": int(len(raw_tr)),
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
