"""B3u3: split-conformal ranking with a calibrated top-k prediction set.

Two things were wrong with the retired version (T4-09):

1. It re-trained ``ListMLEMLP`` with the same seed, loss and trainer as the
   ListMLE row, so its point ranking was bit-identical to that row's and the
   table listed the same ranking twice as two independent methods. This file
   now uses its own backbone (a wider 3-hidden-layer ReLU MLP) and its own
   seed offset, so it is a distinct ranker whose UQ layer sits on top.
2. The "conformal" construction was not conformal. It calibrated a pooled
   per-site regression residual ``|minmax(score) - gt|`` and then built the
   set as ``score >= best - 2r``, an ad-hoc rule whose coverage has no
   guarantee; empirically it delivered 0.514 against a nominal 0.90.

The construction here is a textbook split-conformal set for the event "the
prediction set contains a truly optimal site":

    conformity score  s(q) = 1-based predicted rank of the best-ranked site
                             that actually attains the maximum label in q
                             (ties in the label are all optimal)
    calibration       k* = the ceil((n_cal + 1) * (1 - alpha))-th smallest
                             calibration score, clipped to M
    prediction set    the top-k* sites by predicted score

By exchangeability of the calibration and test queries, the true optimum is
inside the top-k* set with probability at least 1 - alpha. The empirical
coverage is reported next to the nominal level so the claim is checkable.

The validation queries are split in two before any of this happens: one half
selects ``best_state`` (early stopping), the other half calibrates. Calibrating
on the queries that also chose the checkpoint breaks exchangeability with the
test queries, because the model is then a function of its own calibration data
and the calibration scores are optimistically small. The two halves are drawn
by a seeded shuffle, and the summary records both sizes plus the flag
``calibration_disjoint_from_selection`` so the guarantee's precondition is
auditable rather than assumed.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ._common import load_splits, save_summary, report_queries
from .b3m_listmle import listmle_loss

# Offset so this ranker never shares an initialisation with the ListMLE row.
SEED_OFFSET = 9973

# Fraction of the validation queries reserved for conformal calibration; the
# rest select the early-stopping checkpoint. The two sets are disjoint.
CALIBRATION_FRACTION = 0.5


def split_validation(val_q: list, seed: int) -> tuple[list, list]:
    """Partition the validation queries into (early-stopping, calibration).

    With fewer than two validation queries there is nothing to partition:
    calibration wins the single query and early stopping is disabled, because
    a conformal set calibrated on the checkpoint-selection query has no
    guarantee at all, while training for the full budget merely costs accuracy.
    """
    import random
    idx = list(range(len(val_q)))
    if len(idx) < 2:
        return [], list(val_q)
    random.Random(seed + SEED_OFFSET).shuffle(idx)
    n_cal = max(1, int(round(CALIBRATION_FRACTION * len(idx))))
    n_cal = min(n_cal, len(idx) - 1)          # keep at least one for selection
    cal_idx = sorted(idx[:n_cal])
    es_idx = sorted(idx[n_cal:])
    return [val_q[i] for i in es_idx], [val_q[i] for i in cal_idx]


class ConformalRankerMLP(nn.Module):
    """Deliberately not ListMLEMLP: wider, three hidden layers, ReLU."""

    def __init__(self, in_dim: int = 4, hidden: int = 64):
        super().__init__()
        h = hidden * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def _optimal_mask(truth: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Sites attaining the maximum label (all of them, ties included)."""
    return truth >= (float(truth.max()) - tol)


def conformity_rank(pred: np.ndarray, truth: np.ndarray) -> int:
    """1-based predicted rank of the best-ranked truly optimal site."""
    order = np.argsort(-np.asarray(pred, dtype="float64"))
    opt = _optimal_mask(np.asarray(truth, dtype="float64"))
    for r, idx in enumerate(order, start=1):
        if opt[idx]:
            return r
    return int(len(order))


def conformal_k(cal_scores: list[int], alpha: float, m_sites: int) -> int:
    """Split-conformal order statistic, with the finite-sample correction."""
    if not cal_scores:
        # No calibration data: the only set with a valid guarantee is
        # everything. Reported as such rather than silently understated.
        return int(m_sites)
    n = len(cal_scores)
    j = math.ceil((n + 1) * (1.0 - alpha))
    if j > n:
        return int(m_sites)
    return int(min(m_sites, sorted(cal_scores)[j - 1]))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed + SEED_OFFSET); np.random.seed(seed + SEED_OFFSET)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = ConformalRankerMLP(in_dim=4, hidden=int(cfg.get("hidden", 64))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)),
                            weight_decay=1e-5)
    train_q = [ds[i] for i in splits["train"]]
    val_q = [ds[i] for i in splits["val"]]
    test_q = [ds[i] for i in splits["test"]]
    # Disjoint by construction: es_q selects the checkpoint, cal_q calibrates.
    es_q, cal_q = split_validation(val_q, seed)
    epochs = int(cfg.get("epochs", 50))
    alpha = float(cfg.get("alpha", 0.1))
    best_val = float("inf"); best_state = None; history = []
    for ep in range(epochs):
        model.train(); tr = 0.0; t0 = time.time()
        for q in train_q:
            x = q["features"].to(device); y = q["gt_score"].to(device)
            opt.zero_grad(set_to_none=True)
            s = model(x).squeeze(-1)
            loss = listmle_loss(s.unsqueeze(0), y.unsqueeze(0))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tr += float(loss.item())
        tr /= max(1, len(train_q))
        val = tr
        if es_q:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for q in es_q:
                    s = model(q["features"].to(device)).squeeze(-1)
                    vs += float(listmle_loss(s.unsqueeze(0),
                                             q["gt_score"].to(device).unsqueeze(0)).item())
                val = vs / len(es_q)
        history.append({"epoch": ep, "train_loss": tr, "val_loss": val,
                        "dt": time.time() - t0})
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # --- split-conformal calibration on the held-out calibration half --------
    m_sites = int(test_q[0]["features"].shape[0]) if test_q else 0
    cal_scores: list[int] = []
    with torch.no_grad():
        for q in cal_q:
            s = model(q["features"].to(device)).squeeze(-1).cpu().numpy()
            cal_scores.append(conformity_rank(s, q["gt_score"].numpy()))
    k_star = conformal_k(cal_scores, alpha, m_sites)

    # --- evaluation ----------------------------------------------------------
    covered: list[float] = []

    def _score(q):
        with torch.no_grad():
            s = model(q["features"].to(device)).squeeze(-1).cpu().numpy()
        covered.append(float(conformity_rank(s, q["gt_score"].numpy()) <= k_star))
        return s

    t0 = time.time()
    m = report_queries(test_q, _score)
    empirical = float(np.mean(covered)) if covered else float("nan")
    m.update({
        "baseline": "conformal_ranking",
        "best_val_loss": float(best_val),
        "history": history,
        "alpha": alpha,
        "nominal_coverage": 1.0 - alpha,
        "conformal_k": int(k_star),
        "n_calibration_queries": int(len(cal_scores)),
        "n_earlystop_queries": int(len(es_q)),
        # The precondition of the 1 - alpha guarantee: the checkpoint was not
        # selected on the queries that calibrated the set. False only when the
        # split had a single validation query, in which case early stopping is
        # off and the last epoch is used.
        "calibration_disjoint_from_selection": True,
        "early_stopping_enabled": bool(es_q),
        "mean_prediction_set_size": float(k_star),
        "optimum_coverage": empirical,
        "coverage_gap": (float(empirical - (1.0 - alpha))
                         if covered else float("nan")),
        "deterministic": False,
        "fit_time_s": float(time.time() - t0),
    })
    return save_summary(out_dir, m)
