"""B2d: AIJ-style power-law wind criterion evaluated at cruise altitude.

The AIJ pedestrian-wind comfort guideline uses a 5-rank scale based on the
annual exceedance frequency of horizontal wind speed U, with a "dangerous"
rank at U > 15 m/s at pedestrian height. This baseline keeps the AIJ power-law
height adaptation, U_thr(z) = U_thr_ref * (z / z_ref) ** alpha, but re-anchors
the reference value.

T2-08 note on why the anchor moved. The previous version rescaled the
pedestrian 15 m/s "dangerous" threshold UP from z_ref = 10 m to flight
altitude, giving 18.3 to 23.5 m/s over the sampled 35 to 165 m band. Observed
corridor speeds top out near 14.1 m/s even in the strongest inflow slot, so
the exceedance fraction was zero for every trajectory and the score was the
literal constant sigmoid(-2) = 0.1192 with AUC exactly 0.5000. Rescaling
upward is also backwards as a safety criterion: a pedestrian comfort limit is
about people on the ground, and an aircraft above the canopy is not made safer
by the wind being stronger up there. What binds a vehicle is its own
sustained-wind limit, expressed at the altitude it actually flies.

Constants (published operational values, no label access):

    U_THR_REF_MPS = 7.6    17 mph UAM sustained-wind operational threshold,
                           the same value data/task2_synthetic.py uses for
                           SUSTAINED_OPERATIONAL_MPS
    Z_REF_M       = 100.0  nominal UAM cruise altitude, the height at which
                           that limit is quoted
    ALPHA         = 0.16   AIJ / power-law exponent for suburban terrain

Over the sampled 35 to 165 m band this gives thresholds of 6.4 to 8.2 m/s, so
the criterion is reachable in the u06 and u09 inflow slots and essentially
never met in u03. It reads the observed 40 m wind only.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary

U_THR_REF_MPS = 7.6      # sustained-wind operational limit at Z_REF_M [m/s]
Z_REF_M = 100.0          # nominal UAM cruise altitude [m]
ALPHA = 0.16             # power-law exponent, suburban terrain


def _score(waypoints: np.ndarray, wind: np.ndarray, u_thr_ref: float,
           alpha: float, z_ref: float) -> float:
    z = np.clip(waypoints[:, 2], 1.0, None)
    u_thr = u_thr_ref * np.power(z / z_ref, alpha)
    horiz = np.linalg.norm(wind[:, :2], axis=1)
    frac_danger = float((horiz > u_thr).mean())
    return frac_danger


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    test = ds.stacked_arrays(splits["test"])
    wp = test["trajectory"] * ds._norm["wp_scale"].numpy() + ds._norm["wp_center"].numpy()
    wind = test["wind_along_path"] * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
    # ``u_thr_ground_mps`` is still accepted so an old config does not crash,
    # but the reference height it belongs to is now the cruise altitude, so
    # ``u_thr_ref_mps`` is the key to set.
    u_thr_ref = float(cfg.get("u_thr_ref_mps", cfg.get("u_thr_ground_mps", U_THR_REF_MPS)))
    alpha = float(cfg.get("alpha", ALPHA))
    z_ref = float(cfg.get("z_ref_m", Z_REF_M))
    frac_center = float(cfg.get("frac_center", 0.10))
    frac_slope = float(cfg.get("frac_slope", 10.0))
    t0 = time.time()
    frac = np.array([_score(w, u, u_thr_ref, alpha, z_ref) for w, u in zip(wp, wind)])
    inf_time = (time.time() - t0) / max(1, len(frac))
    scores = 1.0 / (1.0 + np.exp(-(frac - frac_center) * frac_slope))
    m = report(test["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "aij_adapted", "u_thr_ref_mps": u_thr_ref,
              "alpha": alpha, "z_ref_m": z_ref,
              "frac_center": frac_center, "frac_slope": frac_slope,
              "exceedance_frac_mean": float(frac.mean()) if len(frac) else 0.0,
              "exceedance_frac_max": float(frac.max()) if len(frac) else 0.0,
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
