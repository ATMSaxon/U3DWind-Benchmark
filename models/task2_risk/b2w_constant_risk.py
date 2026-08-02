"""B2w: constant predictor at the TRAIN-mean risk.

Reference row for the regression columns (T2-09). Task 2's continuous label
occupies a narrow band, so a single constant at the corpus mean risk already
scores a small MAE. Without that number in the table there is no way to tell
whether a reported MAE reflects a model that learned something or only that
the target has little spread. This baseline supplies the floor.

It predicts the mean ``risk_score`` of the TRAIN split for every test
trajectory, so it declares ``output_kind = "risk_estimate"`` and the binary
columns come back as None: a constant carries no ranking information and its
AUC of 0.5 would be an artefact, which ``report`` flags via
``constant_score``.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ._common import load_splits, report, save_summary


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    tr = ds.stacked_arrays(splits["train"])
    te = ds.stacked_arrays(splits["test"])
    train_mean = float(np.mean(tr["risk_score"])) if len(tr["risk_score"]) else 0.5
    t0 = time.time()
    est = np.full(len(te["risk_score"]), train_mean, dtype=float)
    inf_time = (time.time() - t0) / max(1, len(est))
    m = report(te["risk_score"], est,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="risk_estimate")
    m.update({"baseline": "constant_risk",
              "train_mean_risk": train_mean,
              "n_train": int(len(tr["risk_score"])),
              "inference_time_mean_s": float(inf_time)})
    return save_summary(out_dir, m)
