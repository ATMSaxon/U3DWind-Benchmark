"""B2a: gust exceedance count.

Score = fraction of waypoints whose gust proxy exceeds the vehicle's
operational wind limit.

Gust proxy (decision G13, "gust proxy from mean + TKE"):

    U_gust(k) = |U_h(k)| + g * sigma_u(k),   sigma_u = sqrt(2/3 * TKE)

with ``g`` the peak factor (2.0, the same 2-sigma convention the Task 2 label
uses for its own gust term). The criterion is an exceedance of the sustained
wind operational limit by the INSTANTANEOUS speed, i.e. mean plus gust.

T2-08 calibration note. The previous version compared sigma_u alone against a
fixed 3.0 m/s and produced a literally constant score outside the u09 slot,
because a 40 m block-averaged TKE rarely reaches 13.5 m^2/s^2. A criterion
that cannot fire is not a detector: its AUC of 0.5 is an artefact. The
constants below are chosen so the criterion is reachable inside the observed
40 m field:

    GUST_LIMIT_MPS = 7.6   the 17 mph UAM sustained-wind operational
                           threshold (data/task2_synthetic.SUSTAINED_OPERATIONAL_MPS)
    PEAK_FACTOR    = 2.0   2-sigma peak factor

Observed corridor speeds run to roughly 4.7 / 9.6 / 14.1 m/s in the u03 / u06
/ u09 slots, so the criterion is essentially never met in u03, met on part of
a corridor in u06 and often in u09. That is a heuristic with a real operating
range, and it uses only observed 40 m quantities: no label access.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary

GUST_LIMIT_MPS = 7.6      # UAM sustained-wind operational threshold [m/s]
PEAK_FACTOR = 2.0         # sigma -> peak gust conversion


def _score(wind: np.ndarray, tke: np.ndarray, threshold: float,
           peak_factor: float = PEAK_FACTOR) -> float:
    sigma_u = np.sqrt(np.clip(2.0 / 3.0 * tke, 0.0, None))
    horiz = np.linalg.norm(wind[:, :2], axis=1)
    u_gust = horiz + peak_factor * sigma_u
    return float((u_gust > threshold).mean())


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    test = ds.stacked_arrays(splits["test"])
    # De-normalise back to physical units using the TRAIN-fitted stats
    # (load_splits refits them on the train indices, H5/T2-10a).
    mean = float(ds._norm["tke_mean"]); std = float(ds._norm["tke_std"])
    tke_phys = test["tke_along_path"] * std + mean
    wind_phys = (test["wind_along_path"] * ds._norm["wind_std"].numpy()
                 + ds._norm["wind_mean"].numpy())
    thr = float(cfg.get("gust_threshold_mps", GUST_LIMIT_MPS))
    peak_factor = float(cfg.get("peak_factor", PEAK_FACTOR))
    frac_center = float(cfg.get("frac_center", 0.10))
    frac_slope = float(cfg.get("frac_slope", 8.0))
    t0 = time.time()
    frac = np.array([_score(w, k, thr, peak_factor)
                     for w, k in zip(wind_phys, tke_phys)])
    inf_time = (time.time() - t0) / max(1, len(frac))
    # Exceedance fraction -> [0, 1] score, 0.5 at frac == frac_center.
    scores = 1.0 / (1.0 + np.exp(-(frac - frac_center) * frac_slope))
    m = report(test["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({"baseline": "gust_exceedance", "gust_threshold_mps": thr,
              "peak_factor": peak_factor, "frac_center": frac_center,
              "frac_slope": frac_slope,
              "exceedance_frac_mean": float(frac.mean()) if len(frac) else 0.0,
              "exceedance_frac_max": float(frac.max()) if len(frac) else 0.0,
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
