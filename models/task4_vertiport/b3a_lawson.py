"""B3a: Lawson pedestrian-comfort criterion for vertiport ranking.

Lawson's LDDC table defines the fraction of hours a location must not exceed
a given wind speed for a particular activity class ("business walking" is
used here as the analogue of UAM pad operations). We build a per-site score
from the two features that speak to comfort:
    avail_margin     (larger speed margin below the ceiling = better)
    gust_intensity   (smaller = better, gusts breach comfort faster)
Score = w_a * avail_margin - w_g * gust_intensity.

The features are the OBSERVED direction's pad statistics emitted by
``data/task4_sites.py``; the label they are scored against is the
all-direction rose-weighted approach availability, so this rule is a
single-direction heuristic for a multi-direction quantity by construction.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, save_summary


def _score(features_raw: np.ndarray, u_thresh: float, w_a: float,
           w_g: float) -> np.ndarray:
    avail = features_raw[:, 0]
    gust = features_raw[:, 1]
    # Lawson business-walking threshold is ~6 m/s exceeded < 5% of time.
    # Convert the site availability (fraction below u_avail ~ 10 m/s) to a
    # Lawson-style margin: subtract the comfort exceedance fraction.
    exceed = 1.0 - avail
    margin = np.clip(u_thresh - 5.0, 0.0, 20.0) / 20.0   # scale in [0, 1]
    return (w_a * (1.0 - exceed) * (1.0 + margin)) - (w_g * gust)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    u_thresh = float(cfg.get("u_thresh_mps", 6.0))
    w_a = float(cfg.get("w_avail", 1.0))
    w_g = float(cfg.get("w_gust", 0.5))

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy(), u_thresh, w_a, w_g)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({
        "baseline": "lawson",
        "u_thresh_mps": u_thresh, "w_avail": w_a, "w_gust": w_g,
        "deterministic": True,
        "fit_time_s": float(time.time() - t0),
    })
    return save_summary(out_dir, m)
