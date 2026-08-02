"""B3e: IEC 61400-1 availability-style score.

IEC 61400-1 defines turbine Class I-III in terms of site wind-speed
statistics. For UAM, we adapt it to a simple availability proxy: the
observed direction's speed margin below the UAM operational ceiling at the
pad. Ties are broken using the approach-turbulence feature.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, save_summary


def _score(features_raw: np.ndarray, alpha_tie: float) -> np.ndarray:
    avail = features_raw[:, 0]
    approach_turb = features_raw[:, 2]
    lo = float(approach_turb.min()); hi = float(approach_turb.max())
    if hi - lo < 1e-9:
        turb_n = np.zeros_like(approach_turb)
    else:
        turb_n = (approach_turb - lo) / (hi - lo)
    return avail - alpha_tie * turb_n


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    alpha_tie = float(cfg.get("alpha_tie", 0.1))

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy(), alpha_tie)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "iec_availability", "alpha_tie": alpha_tie,
              "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
