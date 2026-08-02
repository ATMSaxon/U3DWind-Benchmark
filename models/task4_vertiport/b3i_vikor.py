"""B3i: VIKOR compromise solution (via pymcdm.methods.VIKOR).

VIKOR returns a Q value in [0, 1] where smaller = better. We negate so
higher = better, matching the ranking convention.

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
           types: np.ndarray, v: float) -> np.ndarray:
    try:
        from pymcdm.methods import VIKOR
        method = VIKOR(v=v)
        Q = np.asarray(method(features_raw.astype("float64"), weights, types),
                       dtype="float64")
        return -Q
    except Exception:
        # Fallback VIKOR
        F = features_raw.astype("float64")
        N, J = F.shape
        best = np.where(types > 0, F.max(axis=0), F.min(axis=0))
        worst = np.where(types > 0, F.min(axis=0), F.max(axis=0))
        span = best - worst
        span[np.abs(span) < 1e-12] = 1.0
        d = (best[None, :] - F) / span[None, :] * weights[None, :]
        S = d.sum(axis=1)
        R = d.max(axis=1)
        S_star, S_worst = S.min(), S.max()
        R_star, R_worst = R.min(), R.max()
        def _norm(x, lo, hi):
            return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)
        Q = v * _norm(S, S_star, S_worst) + (1 - v) * _norm(R, R_star, R_worst)
        return -Q


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train_q = [ds[i] for i in splits["train"]]
    weights, w_source = resolve_weights(cfg, train_q)
    types = np.asarray(cfg.get("types", TYPES.tolist()), dtype="int64")
    v = float(cfg.get("vikor_v", 0.5))

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy(), weights, types, v)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "vikor", "weights": weights.tolist(),
              "weight_source": w_source, "types": types.tolist(), "vikor_v": v,
              "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
