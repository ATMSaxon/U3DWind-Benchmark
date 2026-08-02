"""B3f: AHP with an expert pairwise-comparison matrix.

The 4x4 Saaty matrix below is an elicitation on the integer Saaty scale over
(availability margin, gust intensity, approach turbulence, climb energy),
ordered by how directly each criterion bears on whether a pad can be used:
wind speed at the pad first, then gust intensity, then the turbulence a
descending aircraft meets, and finally the energy cost of the climb, which
is an efficiency concern rather than a go/no-go one.

The retired matrix was ``a_ij = w_i / w_j`` for the label generator's own
blend vector, so its consistency index was -3e-16 and its priority vector
was the answer key by construction. This one is a genuine judgement set:
the priority vector is derived rather than chosen, and the consistency ratio
is computed and written into every run so a reviewer can check it (T4-01).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, save_summary


# Saaty pairwise-comparison matrix (rows/cols: avail, gust, turb, climb).
SAATY_MATRIX = np.array([
    [1.0,     2.0,     3.0,     5.0],
    [1 / 2.0, 1.0,     2.0,     4.0],
    [1 / 3.0, 1 / 2.0, 1.0,     3.0],
    [1 / 5.0, 1 / 4.0, 1 / 3.0, 1.0],
], dtype="float64")

# Saaty's random-consistency index for n = 1..9. An elicitation is accepted
# when CR = CI / RI stays below 0.10.
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
                6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}


def _ahp_weights(A: np.ndarray, n_iter: int = 200) -> np.ndarray:
    """Principal eigenvector via power iteration; returns normalised weights."""
    w = np.ones(A.shape[0], dtype="float64") / A.shape[0]
    for _ in range(n_iter):
        w_next = A @ w
        w_next = w_next / w_next.sum()
        converged = np.linalg.norm(w - w_next) < 1e-12
        w = w_next
        if converged:
            break
    return w / w.sum()


def consistency_ratio(A: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """Return (lambda_max, consistency index CI, consistency ratio CR)."""
    n = A.shape[0]
    lam = float(np.mean((A @ w) / np.clip(w, 1e-12, None)))
    ci = (lam - n) / max(n - 1, 1)
    ri = RANDOM_INDEX.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return lam, float(ci), float(cr)


def _score(features_raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    F = features_raw.astype("float64")
    norm = np.zeros_like(F)
    for j in range(F.shape[1]):
        lo = float(F[:, j].min()); hi = float(F[:, j].max())
        norm[:, j] = 0.5 if hi - lo < 1e-9 else (F[:, j] - lo) / (hi - lo)
    norm[:, 1] = 1.0 - norm[:, 1]
    norm[:, 2] = 1.0 - norm[:, 2]
    norm[:, 3] = 1.0 - norm[:, 3]
    return (norm * weights).sum(axis=1) / float(weights.sum())


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    A = np.asarray(cfg.get("saaty_matrix", SAATY_MATRIX.tolist()), dtype="float64")
    w = _ahp_weights(A)
    lam, ci, cr = consistency_ratio(A, w)

    def scorer(q: dict) -> np.ndarray:
        return _score(q["features_raw"].numpy(), w)

    test_q = [ds[i] for i in splits["test"]]
    t0 = time.time()
    m = report_queries(test_q, scorer)
    m.update({"baseline": "ahp", "weights": w.tolist(),
              "weight_source": "saaty_elicitation",
              "lambda_max": lam, "consistency_index": ci,
              "consistency_ratio": cr, "consistency_ratio_ok": bool(cr < 0.10),
              "deterministic": True,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
