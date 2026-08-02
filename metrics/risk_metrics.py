"""Metrics for Task 2 route risk scoring."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from scipy.stats import spearmanr


def auc_roc(labels, scores) -> float:
    return float(roc_auc_score(labels, scores))


def auc_pr(labels, scores) -> float:
    return float(average_precision_score(labels, scores))


def brier(labels, scores) -> float:
    return float(brier_score_loss(labels, scores))


def spearman_rho(pred, severity) -> float:
    r, _ = spearmanr(pred, severity)
    return float(r)


def expected_cost(labels, scores, threshold: float = 0.5, cost_miss: float = 10.0, cost_fa: float = 1.0) -> float:
    pred = (np.asarray(scores) >= threshold).astype(int)
    y = np.asarray(labels).astype(int)
    fn = ((pred == 0) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    n = len(y)
    return float((cost_miss * fn + cost_fa * fp) / n)
