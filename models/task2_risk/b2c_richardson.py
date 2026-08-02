"""B2c: Gradient Richardson number proxy.

Ri = (N^2) / (|dU/dz|^2 + eps), with N^2 an assumed stable-atmosphere
Brunt-Vaisala frequency squared. Unsafe <-> Ri < 0.25 (Kelvin-Helmholtz).

T2-08 shear floor. The vertical separation between consecutive waypoints was
previously floored at 1e-3 m, so a nearly level corridor produced |dU/dz| of
order 1e3 1/s and Ri of order 1e-10. Ri then sat below 0.25 at every waypoint
of every trajectory and the "fraction unstable" was the constant 1.0, i.e. a
criterion that always fires and therefore discriminates nothing. A vertical
gradient also cannot be resolved below the observation grid: the
model-visible field is a 40 m block average, so DZ_FLOOR_M is that spacing.
With the floor in place, |dU/dz| = |dU| / 40 and Ri crosses 0.25 at
|dU| = 0.8 m/s between consecutive waypoints, which sits inside the observed
range, so the fraction genuinely varies across trajectories.

The criterion reads observed 40 m wind and the waypoint geometry only: no
label access.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary

DZ_FLOOR_M = 40.0     # observed vertical grid spacing; finest resolvable dz


def _score(waypoints: np.ndarray, wind: np.ndarray, n_sq: float,
           dz_floor: float = DZ_FLOOR_M) -> float:
    dz = np.diff(waypoints[:, 2])
    dU = np.linalg.norm(np.diff(wind, axis=0), axis=1)
    safe_dz = np.maximum(np.abs(dz), dz_floor)
    shear_sq = (dU / safe_dz) ** 2 + 1e-9
    Ri = n_sq / shear_sq
    frac_unstable = float((Ri < 0.25).mean())
    return frac_unstable


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    test = ds.stacked_arrays(splits["test"])
    wp = test["trajectory"] * ds._norm["wp_scale"].numpy() + ds._norm["wp_center"].numpy()
    wind = test["wind_along_path"] * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
    n_sq = float(cfg.get("N_sq", 1e-4))  # stable BL default
    dz_floor = float(cfg.get("dz_floor_m", DZ_FLOOR_M))
    t0 = time.time()
    frac = np.array([_score(w, u, n_sq, dz_floor) for w, u in zip(wp, wind)])
    inf_time = (time.time() - t0) / max(1, len(frac))
    scores = 1.0 / (1.0 + np.exp(-(frac - 0.3) * 10.0))
    m = report(test["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "richardson", "N_sq": n_sq, "dz_floor_m": dz_floor,
              "unstable_frac_mean": float(frac.mean()) if len(frac) else 0.0,
              "unstable_frac_std": float(frac.std()) if len(frac) else 0.0,
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
