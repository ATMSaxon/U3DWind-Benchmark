"""B3g: TOPSIS distance-to-ideal ranking (via pymcdm).

Criterion weights come from Shannon entropy over the TRAIN split's decision
matrices, the standard objective MCDM weighting. It reads only the observed
features, never the label. The retired config passed the label generator's
own blend vector ``[0.4, 0.3, 0.2, 0.1]`` (T4-01).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, resolve_weights, save_summary


# +1 = benefit (more is better); -1 = cost (less is better). These signs are
# domain knowledge about the criteria, not information about the label.
TYPES = np.array([1, -1, -1, -1])


def _score(features_raw: np.ndarray, weights: np.ndarray,
           types: np.ndarray) -> np.ndarray:
    try:
        from pymcdm.methods import TOPSIS
        method = TOPSIS()
        return np.asarray(method(features_raw.astype("float64"), weights, types),
                          dtype="float64")
    except Exception:
        # Fallback: vectorised TOPSIS implementation.
        F = features_raw.astype("float64")
        # Vector normalisation
        norm = F / np.sqrt((F ** 2).sum(axis=0, keepdims=True) + 1e-12)
        weighted = norm * weights
        ideal = np.where(types > 0, weighted.max(axis=0), weighted.min(axis=0))
        anti = np.where(types > 0, weighted.min(axis=0), weighted.max(axis=0))
        d_plus = np.linalg.norm(weighted - ideal, axis=1)
        d_minus = np.linalg.norm(weighted - anti, axis=1)
        return d_minus / (d_plus + d_minus + 1e-12)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train_q = [ds[i] for i in splits["train"]]
    weights, w_source = resolve_weights(cfg, train_q)
    types = np.asarray(cfg.get("types", TYPES.tolist()), dtype="int64")

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy(), weights, types)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "topsis", "weights": weights.tolist(),
              "weight_source": w_source, "types": types.tolist(),
              "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
