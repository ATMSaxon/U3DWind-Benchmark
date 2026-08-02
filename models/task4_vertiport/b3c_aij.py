"""B3c: AIJ pedestrian-comfort scoring at rooftop altitude.

The Architectural Institute of Japan (AIJ) guidelines rank locations by
probability of exceedance across four comfort ranks (long stay, short stay,
strolling, moving). For vertiports we use a single "operations" rank tied
to the UAM operational ceiling and penalise the approach-turbulence feature.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, save_summary


AIJ_CLASS_RANGES = np.array([0.10, 0.22, 0.36, 1.0])    # exceedance ranks
AIJ_CLASS_SCORES = np.array([1.00, 0.75, 0.45, 0.20])


def _score(features_raw: np.ndarray) -> np.ndarray:
    exceed = 1.0 - features_raw[:, 0]
    approach_turb = features_raw[:, 2]
    base = np.interp(exceed, AIJ_CLASS_RANGES, AIJ_CLASS_SCORES)
    # approach-turbulence demerit (min-max normalised across the query)
    lo = float(approach_turb.min()); hi = float(approach_turb.max())
    if hi - lo < 1e-9:
        turb_n = np.zeros_like(approach_turb)
    else:
        turb_n = (approach_turb - lo) / (hi - lo)
    return base - 0.25 * turb_n


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy())

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "aij", "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
