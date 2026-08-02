"""B2u4: Split-conformal risk control around XGBoost (Task 2 UQ variant).

Fits the same XGBoost classifier as B2g on the train split, uses the
validation split for conformal calibration, and reports AUC-ROC on the test
set plus the size of the "risk set" -- the fraction of test points whose
predicted probability is within the conformal band around the decision
threshold (tau = 0.5).

Nonconformity score: s(x, y) = 1 - p_y(x)  (standard APS-style).
At alpha = 0.1, the prediction set for each test point is
    {y : 1 - p_y(x) <= q_hat}.
The risk-set size = mean over test points of |prediction set|.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary
from .b2f_random_forest import _to_X


def _make_clf(cfg, seed):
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
    return clf


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    alpha = float(cfg.get("alpha", 0.1))
    tr = ds.stacked_arrays(splits["train"])
    va = ds.stacked_arrays(splits["val"]) if len(splits["val"]) else None
    te = ds.stacked_arrays(splits["test"])
    Xtr, ytr = _to_X(tr), tr["binary_label"]
    Xte = _to_X(te)
    clf = _make_clf(cfg, seed)
    t0 = time.time(); clf.fit(Xtr, ytr); fit_time = time.time() - t0

    # test-time scoring
    t0 = time.time()
    proba_te = clf.predict_proba(Xte) if len(getattr(clf, "classes_", [0, 1])) == 2 \
               else np.stack([np.ones(len(Xte)), np.zeros(len(Xte))], axis=1)
    inf_time = (time.time() - t0) / max(1, len(Xte))
    scores_te = proba_te[:, 1]

    # conformal calibration on val (fallback: reuse training residuals)
    if va is not None and len(va["binary_label"]) > 0:
        Xva = _to_X(va); yva = va["binary_label"]
        proba_va = clf.predict_proba(Xva)
        s_cal = 1.0 - proba_va[np.arange(len(yva)), yva]
    else:
        proba_tr = clf.predict_proba(Xtr)
        s_cal = 1.0 - proba_tr[np.arange(len(ytr)), ytr]
    n = len(s_cal)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(k, n) - 1
    q_hat = float(np.sort(s_cal)[k]) if n > 0 else float("nan")

    # prediction-set sizes for test points
    # set size at test point i = sum_y 1[1 - p_y(x_i) <= q_hat]
    set_sizes = ((1.0 - proba_te) <= q_hat).sum(axis=1).astype(float)
    risk_set_size = float(np.mean(set_sizes))
    # empirical marginal coverage
    true_s = 1.0 - proba_te[np.arange(len(te["binary_label"])), te["binary_label"]]
    emp_coverage = float(np.mean(true_s <= q_hat))

    # T2-09: split conformal wraps a classifier, so the only surface it owns
    # is the class probability. The regression columns stay None.
    m = report(te["risk_score"], scores_te,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability")
    m.update({
        "baseline": "xgboost_conformal",
        "alpha": alpha,
        "conformal_q_hat": q_hat,
        "risk_set_size_mean": risk_set_size,
        "empirical_coverage": emp_coverage,
        "fit_time_s": float(fit_time),
        "inference_time_mean_s": float(inf_time),
    })
    return save_summary(out_dir, m)
