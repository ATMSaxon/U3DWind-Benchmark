"""B3h: PROMETHEE-II outranking (via pymcdm.methods.PROMETHEE_II).

PROMETHEE-II returns a net flow in [-1, 1] (higher = better). A usual/V-shape
preference function is used with default parameters; thresholds default to
the per-criterion standard deviation.

Criterion weights come from Shannon entropy over the TRAIN split, an
objective weighting with no label access, replacing the label generator's
own blend vector that the retired config passed in (T4-01).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, resolve_weights, save_summary


TYPES = np.array([1, -1, -1, -1])


def _score(features_raw: np.ndarray, weights: np.ndarray,
           types: np.ndarray) -> np.ndarray:
    try:
        from pymcdm.methods import PROMETHEE_II
        method = PROMETHEE_II(preference_function="usual")
        return np.asarray(method(features_raw.astype("float64"), weights, types),
                          dtype="float64")
    except Exception:
        # Fallback: usual-preference PROMETHEE-II implementation.
        F = features_raw.astype("float64")
        N, J = F.shape
        # Normalise (flip cost criteria)
        for j in range(J):
            lo = F[:, j].min(); hi = F[:, j].max()
            if hi - lo < 1e-12:
                F[:, j] = 0.5
            else:
                F[:, j] = (F[:, j] - lo) / (hi - lo)
            if types[j] < 0:
                F[:, j] = 1.0 - F[:, j]
        # Usual preference: P(a,b) = 1 if a > b else 0, per criterion.
        pi = np.zeros((N, N), dtype="float64")
        for j in range(J):
            d = F[:, j:j + 1] - F[:, j:j + 1].T
            pi += weights[j] * (d > 0).astype("float64")
        pi /= max(float(weights.sum()), 1e-12)
        phi_plus = pi.mean(axis=1)
        phi_minus = pi.mean(axis=0)
        return phi_plus - phi_minus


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
    m.update({"baseline": "promethee", "weights": weights.tolist(),
              "weight_source": w_source, "types": types.tolist(),
              "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
