"""B3b: NEN 8100 (Dutch pedestrian wind comfort) adapted to UAM altitudes.

NEN 8100 defines quality classes A-E based on the fraction of hours with
hourly-mean wind > 5 m/s (class A: <2.5%, ..., class E: >20%). We adapt
the threshold to UAM cruise ceiling (configurable, default 10 m/s) and
map the exceedance fraction to a continuous ranking score.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, save_summary


# NEN 8100 class cut-offs on exceedance fraction. We map them to a
# continuous [0,1] score via linear interpolation.
NEN_CUTOFFS = np.array([0.025, 0.05, 0.10, 0.20, 1.0])
NEN_SCORES = np.array([1.00, 0.85, 0.65, 0.35, 0.05])


def _score(features_raw: np.ndarray) -> np.ndarray:
    exceed = 1.0 - features_raw[:, 0]      # fraction above operational ceiling
    gust = features_raw[:, 1]
    base = np.interp(exceed, NEN_CUTOFFS, NEN_SCORES)
    # gust-adjusted demerits (up to -0.2)
    return base - 0.2 * gust


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy())

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "nen8100", "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
