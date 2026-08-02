"""B3d: uninformed weighted-sum composite over the observed-direction features.

The simplest honest rule-based aggregator: min-max scale the four observed
site features within the query, flip the three cost criteria, and average
them with EQUAL weights. Equal weighting is a documented heuristic choice,
not a fit to the label; the retired version of this file hard-coded
``[0.4, 0.3, 0.2, 0.1]``, which was the label generator's own blend vector
and turned the baseline into a bit-exact answer key (T4-01).

Naming note: a query is a single observed direction, so the annual rose
weight of that sector is a per-query constant. Multiplying every site by it
cannot change the within-query ranking, so the "rose-weighted" annual
estimate under a single observation IS this weighted sum. The identity is
stated here rather than hidden behind the registered name.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, resolve_weights, save_summary


def _score(features_raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    F = features_raw.astype("float64")
    norm = np.zeros_like(F)
    for j in range(F.shape[1]):
        lo = float(F[:, j].min()); hi = float(F[:, j].max())
        norm[:, j] = 0.5 if hi - lo < 1e-9 else (F[:, j] - lo) / (hi - lo)
    # availability margin higher=better; gust/turb/climb smaller=better.
    norm[:, 1] = 1.0 - norm[:, 1]
    norm[:, 2] = 1.0 - norm[:, 2]
    norm[:, 3] = 1.0 - norm[:, 3]
    return (norm * weights).sum(axis=1) / float(weights.sum())


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train_q = [ds[i] for i in splits["train"]]
    weights, w_source = resolve_weights(cfg, train_q)

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy(), weights)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "windrose_avg", "weights": weights.tolist(),
              "weight_source": w_source, "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
