"""B3w: linear-in-features probe, the circularity audit row.

Ordinary least squares from the four observed site features to the label,
fitted on the train split and applied unchanged at test. This is not a
competitor: it is the diagnostic the Task 4 redesign has to pass. If a
four-parameter linear map of the exposed features recovers the label, the
task is circular no matter how the label is described, which is exactly what
happened when the label was a min-max weighted sum of those same features
(T4-01 / T4-04).

Report its test Kendall tau next to the learned rankers. The task is only
publishable if the learned rankers sit clearly above this row.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report_queries, save_summary


def _design(queries: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.concatenate([q["features_raw"].numpy() for q in queries], axis=0)
    y = np.concatenate([q["gt_score"].numpy() for q in queries], axis=0)
    X = np.concatenate([X.astype("float64"),
                        np.ones((X.shape[0], 1), dtype="float64")], axis=1)
    return X, y.astype("float64")


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train_q = [ds[i] for i in splits["train"]]
    test_q = [ds[i] for i in splits["test"]]
    if not train_q:
        raise RuntimeError("Linear probe requires training queries.")
    X, y = _design(train_q)
    t0 = time.time()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2_train = 1.0 - float(((X @ beta - y) ** 2).sum()) / \
        max(float(((y - y.mean()) ** 2).sum()), 1e-12)
    fit_time = time.time() - t0

    def scorer(q: dict) -> np.ndarray:
        F = q["features_raw"].numpy().astype("float64")
        F = np.concatenate([F, np.ones((F.shape[0], 1))], axis=1)
        return F @ beta

    m = report_queries(test_q, scorer)
    m.update({"baseline": "linear_probe", "coefficients": beta.tolist(),
              "train_r2": r2_train, "deterministic": True,
              "audit_role": "circularity_upper_bound_for_linear_feature_maps",
              "fit_time_s": float(fit_time)})
    return save_summary(out_dir, m)
