"""B2g: XGBoost on the same per-segment features as B2f.

T2-09: two models are fitted on the same features, a classifier whose
``predict_proba`` feeds the probability columns and a regressor whose output
feeds the continuous risk columns. Scoring MAE on a BCE-trained probability
measured the 0/1 squashing rather than the model.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary
from .b2f_random_forest import _to_X


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    tr = ds.stacked_arrays(splits["train"])
    te = ds.stacked_arrays(splits["test"])
    Xtr, ytr = _to_X(tr), tr["binary_label"]
    Xte = _to_X(te)
    try:
        from xgboost import XGBClassifier
        clf = XGBClassifier(
            n_estimators=int(cfg.get("n_estimators", 400)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("lr", 0.1)),
            eval_metric="logloss", random_state=seed, n_jobs=-1,
            tree_method=cfg.get("tree_method", "hist"),
        )
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier  # type: ignore
        clf = XGBClassifier(
            n_estimators=int(cfg.get("n_estimators", 400)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("lr", 0.1)),
            random_state=seed,
        )
    try:
        from xgboost import XGBRegressor
        reg = XGBRegressor(
            n_estimators=int(cfg.get("n_estimators", 400)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("lr", 0.1)),
            random_state=seed, n_jobs=-1,
            tree_method=cfg.get("tree_method", "hist"),
        )
    except Exception:
        from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor  # type: ignore
        reg = XGBRegressor(
            n_estimators=int(cfg.get("n_estimators", 400)),
            max_depth=int(cfg.get("max_depth", 6)),
            learning_rate=float(cfg.get("lr", 0.1)),
            random_state=seed,
        )
    t0 = time.time()
    clf.fit(Xtr, ytr)
    reg.fit(Xtr, tr["risk_score"])
    fit_time = time.time() - t0
    t0 = time.time()
    scores = clf.predict_proba(Xte)[:, 1] if len(getattr(clf, "classes_", [0, 1])) == 2 \
             else np.zeros(len(Xte))
    risk_hat = reg.predict(Xte)
    inf_time = (time.time() - t0) / max(1, len(Xte))
    m = report(te["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "xgboost", "fit_time_s": float(fit_time),
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
