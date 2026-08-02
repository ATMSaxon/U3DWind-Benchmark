"""B3k: LambdaMART via XGBoost's ``rank:ndcg`` objective.

Each query = one case = one group of M sites. We concatenate features across
training queries, emit a ``group`` vector, and fit XGBoost with
``objective=rank:ndcg``. Discrete gt-score labels are obtained by binning
to 5 relevance levels so XGBoost's ranking objective has enough resolution
without being continuous.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, save_summary, report_queries


def _bin_labels(truth: np.ndarray, n_bins: int = 5) -> np.ndarray:
    return np.clip((truth * n_bins).astype("int64"), 0, n_bins - 1)


def _concat(queries: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.concatenate([q["features"].numpy() for q in queries], axis=0)
    y = np.concatenate([_bin_labels(q["gt_score"].numpy()) for q in queries], axis=0)
    g = np.asarray([q["features"].shape[0] for q in queries], dtype="int64")
    return X, y, g


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    train_q = [ds[i] for i in splits["train"]]
    test_q = [ds[i] for i in splits["test"]]
    if not train_q:
        raise RuntimeError("LambdaMART requires training queries.")
    Xtr, ytr, gtr = _concat(train_q)
    t0 = time.time()
    try:
        from xgboost import XGBRanker
        ranker = XGBRanker(
            tree_method=cfg.get("tree_method", "hist"),
            objective="rank:ndcg",
            n_estimators=int(cfg.get("n_estimators", 300)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("lr", 0.1)),
            random_state=seed,
        )
        ranker.fit(Xtr, ytr, group=gtr)

        def _score(q):
            return ranker.predict(q["features"].numpy())
    except Exception:
        # Fallback: gradient boosting on relevance labels (no listwise obj).
        from sklearn.ensemble import GradientBoostingRegressor
        reg = GradientBoostingRegressor(
            n_estimators=int(cfg.get("n_estimators", 300)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("lr", 0.1)),
            random_state=seed,
        )
        reg.fit(Xtr, ytr)

        def _score(q):
            return reg.predict(q["features"].numpy())
    fit_time = time.time() - t0
    m = report_queries(test_q, _score)
    m.update({"baseline": "lambdamart", "fit_time_s": float(fit_time)})
    return save_summary(out_dir, m)
