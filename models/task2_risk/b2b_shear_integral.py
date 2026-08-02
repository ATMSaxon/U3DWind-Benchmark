"""B2b: Line integral of |dU/dz| along trajectory, Simpson's rule,
weighted by vehicle kinetic energy ~= 0.5 m V^2.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary

VEHICLE_MASS_KG = 1200.0
REF_V = 25.0


def _score(waypoints: np.ndarray, wind: np.ndarray) -> float:
    # |dU/dz|: approximate shear magnitude between consecutive waypoints along z
    dz = np.diff(waypoints[:, 2])
    dU = np.linalg.norm(np.diff(wind, axis=0), axis=1)
    safe_dz = np.where(np.abs(dz) > 1e-3, dz, np.sign(dz + 1e-9) * 1e-3)
    shear = np.abs(dU / safe_dz)   # (19,)
    # Simpson's rule over N-1 intervals; pad to even if needed
    n = len(shear)
    if n % 2 == 0:
        # Use trapezoid fallback on last point
        total = float(np.trapezoid(shear[:-1])) + float(shear[-1])
    else:
        total = float(np.trapezoid(shear))
    ke = 0.5 * VEHICLE_MASS_KG * REF_V ** 2
    return float(total * ke / 1e6)   # scale into ~[0, 10]


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    test = ds.stacked_arrays(splits["test"])
    # De-normalise waypoints & wind back to physical units
    wp = test["trajectory"] * ds._norm["wp_scale"].numpy() + ds._norm["wp_center"].numpy()
    wind = test["wind_along_path"] * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
    t0 = time.time()
    raw = np.array([_score(w, u) for w, u in zip(wp, wind)])
    inf_time = (time.time() - t0) / max(1, len(raw))
    scores = 1.0 / (1.0 + np.exp(-(raw - 1.0)))
    # T2-09: this is a detector score, not an estimate of R. Declaring the kind
    # keeps it out of the MAE/RMSE columns instead of letting a squashed shear
    # integral be scored as a regression of the risk.
    m = report(test["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "shear_integral", "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
