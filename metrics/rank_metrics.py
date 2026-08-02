"""Metrics for Task 4 vertiport site ranking.

The task was numbered 3 in an earlier draft; the file header said so long
after the renumbering, which is how a Task 4 table ends up next to a Task 3
caption.

NDCG gains
    The manuscript states DCG = sum_i (2^rel_i - 1) / log2(i + 1), so
    EXPONENTIAL gains are the default here. Linear gains stay available
    (``gain="linear"``) because the Task 4 relevance is a continuous
    availability in [0, 1] rather than a graded integer label: over that
    range 2^rel - 1 is close to rel (equal at 0 and 1, at most 0.086 apart),
    so the two conventions give similar numbers but different random-ranker
    floors. Whichever is used must be named in the table caption; every
    Task 4 summary carries it under ``ndcg_gain``.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau

# Gain conventions for NDCG. "exponential" matches the manuscript formula.
NDCG_GAINS = ("exponential", "linear")
DEFAULT_NDCG_GAIN = "exponential"


def ndcg_gains(rel: np.ndarray, gain: str = DEFAULT_NDCG_GAIN) -> np.ndarray:
    """Map relevance values to gains under the named convention."""
    rel = np.asarray(rel, dtype="float64")
    if gain == "exponential":
        return np.exp2(rel) - 1.0
    if gain == "linear":
        return rel
    raise ValueError(f"Unknown NDCG gain {gain!r}; known: {list(NDCG_GAINS)}")


def ndcg_at_k(scores_pred: np.ndarray, scores_true: np.ndarray, k: int,
              gain: str = DEFAULT_NDCG_GAIN) -> float:
    """NDCG@k with the manuscript's exponential gains by default."""
    scores_true = np.asarray(scores_true, dtype="float64")
    order = np.argsort(-np.asarray(scores_pred, dtype="float64"))[:k]
    gains = ndcg_gains(scores_true[order], gain)
    discounts = 1.0 / np.log2(np.arange(len(gains)) + 2)
    dcg = (gains * discounts).sum()
    ideal = ndcg_gains(np.sort(scores_true)[::-1][:k], gain)
    idcg = (ideal * discounts[: len(ideal)]).sum()
    return float(dcg / max(idcg, 1e-12))


def mean_reciprocal_rank(scores_pred: np.ndarray, is_relevant: np.ndarray) -> float:
    order = np.argsort(-scores_pred)
    for rank, idx in enumerate(order, start=1):
        if is_relevant[idx]:
            return 1.0 / rank
    return 0.0


def kendall(scores_pred: np.ndarray, scores_true: np.ndarray) -> float:
    t, _ = kendalltau(scores_pred, scores_true)
    return float(t)


def precision_at_k(scores_pred: np.ndarray, is_relevant: np.ndarray, k: int) -> float:
    order = np.argsort(-scores_pred)[:k]
    return float(is_relevant[order].sum() / k)
