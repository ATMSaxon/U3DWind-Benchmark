"""B2f: RandomForest on per-segment aggregated features.

Features per trajectory (length F=16):
    mean/std/max of horizontal wind speed, vertical wind speed, TKE, shear,
    trajectory length, mean altitude, peak shear location.

G12 leakage note: ``horiz.max()`` and ``tke.max()`` below were the exact
sufficient statistics of the pre-G12 risk label (risk =
max(max_horiz/7.6, 2*sqrt(2/3*tke.max())/7.62, max_horiz/12.0)/1.4), which
drove AUC-ROC to ~1.000. Under the reconstructed pipeline these aggregates
are computed from OBSERVATION-GRADE inputs (40 m block-averaged field +
Gaussian noise, data/task2_synthetic.py), so they are legitimate noisy
covariates of the full-resolution label rather than a copy of it.
Task2Dataset refuses to load pre-G12 payloads, so this file cannot silently
regress to the leaky configuration.

T2-09: the baseline fits two forests on the same features, a classifier for
the probability columns and a regressor for the continuous risk columns. The
classifier's ``predict_proba`` is pushed towards 0/1 by its own objective
while R lives around [0.38, 0.65], so reporting MAE on it measured the
squashing rather than the model.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ._common import load_splits, report, save_summary


def _features(wp: np.ndarray, wind: np.ndarray, tke: np.ndarray, shear: np.ndarray) -> np.ndarray:
    horiz = np.linalg.norm(wind[:, :2], axis=1)
    vert = np.abs(wind[:, 2])
    ds = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    feats = [
        horiz.mean(), horiz.std(), horiz.max(),
        vert.mean(), vert.std(), vert.max(),
        tke.mean(), tke.std(), tke.max(),
        shear.mean(), shear.std(), shear.max(),
        float(ds.sum()), wp[:, 2].mean(),
        float(np.argmax(shear)) / max(len(shear), 1),
        float(np.argmax(horiz)) / max(len(horiz), 1),
    ]
    return np.asarray(feats, dtype="float32")


def _to_X(pack: dict) -> np.ndarray:
    return np.stack([
        _features(wp, w, t, s)
        for wp, w, t, s in zip(pack["trajectory"], pack["wind_along_path"],
                               pack["tke_along_path"], pack["shear"])
    ])


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    tr = ds.stacked_arrays(splits["train"])
    te = ds.stacked_arrays(splits["test"])
    Xtr, ytr = _to_X(tr), tr["binary_label"]
    Xte = _to_X(te)
    clf = RandomForestClassifier(
        n_estimators=int(cfg.get("n_estimators", 400)),
        max_depth=cfg.get("max_depth", None),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 2)),
        random_state=seed, n_jobs=-1,
    )
    reg = RandomForestRegressor(
        n_estimators=int(cfg.get("n_estimators", 400)),
        max_depth=cfg.get("max_depth", None),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 2)),
        random_state=seed, n_jobs=-1,
    )
    t0 = time.time()
    clf.fit(Xtr, ytr)
    reg.fit(Xtr, tr["risk_score"])
    fit_time = time.time() - t0
    t0 = time.time()
    scores = clf.predict_proba(Xte)[:, 1] if len(clf.classes_) == 2 else np.zeros(len(Xte))
    risk_hat = reg.predict(Xte)
    inf_time = (time.time() - t0) / max(1, len(Xte))
    m = report(te["risk_score"], scores,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "random_forest", "n_estimators": int(cfg.get("n_estimators", 400)),
              "fit_time_s": float(fit_time), "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
