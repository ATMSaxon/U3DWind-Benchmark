"""Shared helpers for Task 4 vertiport-ranking baselines.

Every baseline imports from here:
    - ``resolve_manifest``: turn a config's ``manifest`` into a real path,
      relative to ``cache_root`` (config key, ``LAAT_CACHE_ROOT`` env var, or
      the server default) so a released config runs off the server
    - ``load_splits``: build the Task4Dataset + ID/SO/CC split indices, with
      the normalisation fitted on the TRAIN indices only
    - ``rank_metrics``: NDCG@5/@10, MRR, Kendall tau, Precision@top-3
    - ``report_queries``: run a scorer over the test queries and average
    - ``save_summary``: write ``summary.json`` + return dict
    - ``entropy_weights`` / ``resolve_weights``: objective MCDM criterion
      weights fitted on the train split (no label access)
    - ``train_dl_ranker``: reusable listwise DL training loop

Every baseline's ``train_and_evaluate`` must receive a single ``cfg`` dict and
return a summary dict (saved to ``out_dir/summary.json``).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path, PurePath, PureWindowsPath
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.task4_dataset import Task4Dataset, split_indices, split_report
from metrics.rank_metrics import (
    DEFAULT_NDCG_GAIN, ndcg_at_k, mean_reciprocal_rank, kendall, precision_at_k
)

# Where a relative ``manifest:`` is resolved from. The deployment target is the
# Windows server, so its cache root stays the default and no committed run
# changes path; but a config that hard-codes ``D:/...`` cannot be run from the
# GitHub release, so the drive letter now lives in ONE place per config and can
# be overridden by an environment variable without editing 21 files (T4-10d).
CACHE_ROOT_ENV = "LAAT_CACHE_ROOT"
DEFAULT_CACHE_ROOT = "D:/zhoushixiong/laat_benchmarks/cache"

# A site counts as "relevant" when its wind-rose availability clears this
# operational bar. The retired definition was "top 10 of truth", which
# manufactures a full-range relevance set even when the true spread across
# the site set is negligible (T4-03e).
RELEVANCE_AVAILABILITY = 0.95

# ``load_splits`` records the cache provenance here so ``save_summary`` can
# stamp every run without changing the signature of 20 baselines. One
# baseline runs per process (scripts/run_benchmark.py), so a module-level
# slot is unambiguous.
_LAST_PROVENANCE: dict = {}


# ---- dataset plumbing -------------------------------------------------------
def _is_absolute(spec: str) -> bool:
    """Absolute on either platform, so ``D:/...`` counts on Linux too."""
    return PurePath(spec).is_absolute() or PureWindowsPath(spec).is_absolute()


def cache_root(cfg: dict | None = None) -> str:
    """Resolve the cache root: env var, then config, then the server default."""
    env = os.environ.get(CACHE_ROOT_ENV)
    if env:
        return env
    return str((cfg or {}).get("cache_root") or DEFAULT_CACHE_ROOT)


def resolve_manifest(cfg: dict) -> Path:
    """Resolve ``cfg['manifest']`` against the cache root.

    An absolute ``manifest`` is honoured as-is (older configs and ad-hoc runs
    keep working); a relative one, which is what the configs now ship, is
    joined onto ``cache_root``.
    """
    spec = str(cfg["manifest"])
    if _is_absolute(spec):
        return Path(spec)
    root = cache_root(cfg)
    return Path(root.replace("\\", "/").rstrip("/") + "/" + spec.replace("\\", "/"))


def load_splits(cfg: dict, split: str, held_out_city: str,
                seed: int) -> tuple[Task4Dataset, dict[str, list[int]]]:
    """Load the cache, draw the split, then fit normalisation on train only.

    The dataset is constructed with an identity normalisation; the statistics
    are fitted after the split so no held-out case contributes its mean or
    variance to the training distribution (H5 / T4-06).
    """
    manifest = resolve_manifest(cfg)
    ds = Task4Dataset(manifest, normalize=cfg.get("normalize", True))
    splits = split_indices(ds, split=split, held_out_city=held_out_city,
                           seed=seed)
    train_idx = list(splits["train"])
    held = set(splits.get("val", [])) | set(splits.get("test", []))
    overlap = sorted(set(train_idx) & held)
    if overlap:
        raise RuntimeError(
            f"train indices {overlap[:5]} also appear in val/test; "
            f"normalisation would be fitted on held-out cases."
        )
    ds.refit_norm(train_idx)

    global _LAST_PROVENANCE
    _LAST_PROVENANCE = {
        **ds.provenance(),
        "split": split,
        "held_out_city": held_out_city,
        "seed": int(seed),
        "split_counts": split_report(ds, splits),
        "norm_fit_on": "train",
        "norm_stats": ds.norm_stats(),
    }
    return ds, splits


# ---- metrics ----------------------------------------------------------------
def _relevance_mask(truth: np.ndarray, top_k_relevant: int,
                    rel_threshold: float | None) -> np.ndarray:
    """Operational relevance, falling back to top-k when nothing clears it."""
    if rel_threshold is not None:
        mask = truth >= rel_threshold
        if mask.any():
            return mask
    mask = np.zeros_like(truth, dtype=bool)
    mask[np.argsort(-truth)[:top_k_relevant]] = True
    return mask


def rank_metrics(pred: np.ndarray, truth: np.ndarray,
                 top_k_relevant: int = 10, p_at_k: int = 3,
                 rel_threshold: float | None = RELEVANCE_AVAILABILITY,
                 ndcg_gain: str = DEFAULT_NDCG_GAIN) -> dict:
    """All listwise metrics for a single query. ``pred`` and ``truth`` are
    (M,) score arrays (higher = better).

    ``ndcg_gain`` defaults to the manuscript's exponential (2^rel - 1) gains;
    the choice is reported next to the numbers by ``report_queries``.
    """
    pred = np.asarray(pred, dtype="float64")
    truth = np.asarray(truth, dtype="float64")
    if pred.shape != truth.shape:
        raise ValueError(f"pred {pred.shape} vs truth {truth.shape}")
    is_relevant = _relevance_mask(truth, top_k_relevant, rel_threshold)
    # Kendall tau is undefined when either vector is constant. A constant
    # PREDICTION carries no ranking information, so it scores 0 rather than
    # being silently dropped from the average; a constant TRUTH leaves
    # nothing to recover, so the query is excluded and counted in n_valid
    # (T4-10b: the retired code dropped both cases with no indication).
    if float(np.ptp(truth)) <= 0.0:
        tau = float("nan")
    elif float(np.ptp(pred)) <= 0.0:
        tau = 0.0
    else:
        tau = kendall(pred, truth)
        if not np.isfinite(tau):
            tau = 0.0
    return {
        "ndcg_at_5": ndcg_at_k(pred, truth, 5, gain=ndcg_gain),
        "ndcg_at_10": ndcg_at_k(pred, truth, 10, gain=ndcg_gain),
        "mrr": mean_reciprocal_rank(pred, is_relevant),
        "kendall_tau": tau,
        "precision_top3": precision_at_k(pred, is_relevant, p_at_k),
    }


# The metric columns every Task 4 summary carries, so the empty-split branch of
# ``aggregate_query_metrics`` can emit the same key set as the populated one.
QUERY_METRIC_KEYS = ("ndcg_at_5", "ndcg_at_10", "mrr", "kendall_tau",
                     "precision_top3")


def aggregate_query_metrics(per_q: list[dict]) -> dict:
    """Average per-query metric dicts, reporting the valid denominator.

    ``n_valid_<metric>`` is emitted whenever a metric was averaged over fewer
    than ``n_queries`` queries, so a Kendall column computed on a smaller
    denominator than its neighbours is visible in the table instead of silent.
    """
    if not per_q:
        # Same key set as the populated branch: a table keyed on ndcg_at_5 must
        # not KeyError only when a split came out empty.
        out = {k: float("nan") for k in QUERY_METRIC_KEYS}
        out.update({"n_queries": 0, "n_test": 0})
        return out
    keys = list(per_q[0].keys())
    out: dict = {"n_queries": int(len(per_q)), "n_test": int(len(per_q))}
    for k in keys:
        vals = np.array([float(q[k]) for q in per_q], dtype="float64")
        mask = np.isfinite(vals)
        out[k] = float(vals[mask].mean()) if mask.any() else float("nan")
        if int(mask.sum()) != len(per_q):
            out[f"n_valid_{k}"] = int(mask.sum())
    return out


def score_fingerprint(score_vectors: list[np.ndarray]) -> str:
    """Stable digest of a baseline's test-set score vectors.

    Two baselines that emit the same fingerprint produce the same ranking and
    must not be presented as independent methods (T4-09). The digest is
    rank-based, so a monotone rescaling of the same ranking still collides.
    """
    import hashlib
    h = hashlib.sha256()
    for s in score_vectors:
        order = np.argsort(np.argsort(-np.asarray(s, dtype="float64")))
        h.update(order.astype("int32").tobytes())
    return h.hexdigest()[:16]


def report_queries(queries: list[dict], scorer: Callable[[dict], np.ndarray],
                   top_k_relevant: int = 10, p_at_k: int = 3,
                   rel_threshold: float | None = RELEVANCE_AVAILABILITY,
                   ndcg_gain: str = DEFAULT_NDCG_GAIN) -> dict:
    """Run ``scorer`` on each query dict, compute metrics, and average."""
    per_q = []
    inf_times = []
    preds: list[np.ndarray] = []
    for q in queries:
        t0 = time.time()
        pred = np.asarray(scorer(q))
        inf_times.append(time.time() - t0)
        preds.append(pred)
        truth = q["gt_score"].numpy() if hasattr(q["gt_score"], "numpy") \
                else np.asarray(q["gt_score"])
        per_q.append(rank_metrics(pred, truth, top_k_relevant=top_k_relevant,
                                  p_at_k=p_at_k, rel_threshold=rel_threshold,
                                  ndcg_gain=ndcg_gain))
    agg = aggregate_query_metrics(per_q)
    agg["inference_time_mean_s"] = float(np.mean(inf_times)) if inf_times else 0.0
    agg["score_fingerprint"] = score_fingerprint(preds)
    # Which NDCG convention produced the two NDCG columns. The caption has to
    # say it, so the number has to carry it.
    agg["ndcg_gain"] = str(ndcg_gain)
    agg["relevance_threshold"] = (float(rel_threshold)
                                  if rel_threshold is not None else None)
    return agg


# ---- MCDM criterion weights (no label access) -------------------------------
def entropy_weights(queries: list[dict], n_criteria: int = 4) -> np.ndarray:
    """Shannon-entropy objective weights over the TRAIN decision matrices.

    Standard objective MCDM weighting: a criterion that discriminates little
    between alternatives carries high entropy and gets a small weight. It
    reads only the observed features, never the label, so it cannot encode
    the answer key the retired ``GT_WEIGHTS`` configs did (T4-01).
    """
    mats = [q["features_raw"].numpy() if hasattr(q["features_raw"], "numpy")
            else np.asarray(q["features_raw"]) for q in queries]
    if not mats:
        return np.full(n_criteria, 1.0 / n_criteria, dtype="float64")
    X = np.concatenate(mats, axis=0).astype("float64")
    # Shift to non-negative: the 20 percent sensor noise can push a
    # non-negative feature slightly below zero.
    X = X - X.min(axis=0, keepdims=True)
    col = X.sum(axis=0, keepdims=True)
    col[col <= 1e-12] = 1.0
    P = X / col
    n = X.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(P > 0, np.log(P), 0.0)
    e = -(P * logs).sum(axis=0) / np.log(max(n, 2))
    d = np.clip(1.0 - e, 0.0, None)
    if d.sum() <= 1e-12:
        return np.full(n_criteria, 1.0 / n_criteria, dtype="float64")
    return d / d.sum()


def resolve_weights(cfg: dict, train_queries: list[dict],
                    n_criteria: int = 4) -> tuple[np.ndarray, str]:
    """Resolve ``cfg['weights']`` into a weight vector plus its provenance.

    ``weights: entropy`` fits Shannon-entropy weights on the train split;
    ``weights: equal`` (or a missing key) uses uniform weights; an explicit
    list is used verbatim and reported as a documented expert choice.
    """
    spec = cfg.get("weights", "equal")
    if isinstance(spec, str):
        if spec == "entropy":
            return entropy_weights(train_queries, n_criteria), "entropy_train_split"
        if spec == "equal":
            return (np.full(n_criteria, 1.0 / n_criteria, dtype="float64"),
                    "equal")
        raise ValueError(f"Unknown weights spec: {spec!r}")
    w = np.asarray(spec, dtype="float64")
    if w.size != n_criteria:
        raise ValueError(f"weights must have {n_criteria} entries, got {w.size}")
    return w / max(float(w.sum()), 1e-12), "config_expert"


# ---- persistence ------------------------------------------------------------
def save_summary(out_dir: Path, summary: dict,
                 provenance: dict | None = None) -> dict:
    """Write ``summary.json``, stamping the cache provenance into every run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = provenance if provenance is not None else _LAST_PROVENANCE
    if prov:
        summary.setdefault("provenance", prov)
        summary.setdefault("manifest_sha256", prov.get("manifest_sha256"))
        summary.setdefault("seed", prov.get("seed"))
        counts = prov.get("split_counts", {})
        summary.setdefault("n_test", counts.get("n_test"))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---- reusable DL training loop ---------------------------------------------
def listwise_ce_loss(scores: torch.Tensor, truth: torch.Tensor,
                     eps: float = 1e-9) -> torch.Tensor:
    """Plackett-Luce top-one softmax loss (ListNet formulation)."""
    t = truth - truth.max()
    pt = torch.softmax(t, dim=-1)
    lp = torch.log_softmax(scores, dim=-1)
    return -(pt * lp).sum(dim=-1).mean()


def train_dl_ranker(model: nn.Module, ds: Task4Dataset, splits: dict,
                    cfg: dict, device: torch.device,
                    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
                    = listwise_ce_loss,
                    in_dim: int = 4) -> dict:
    """Standard DL ranking trainer: one query per optimiser step.

    Assumes ``model(features)`` returns (M,) scores for a single query.
    """
    epochs = int(cfg.get("epochs", 50))
    lr = float(cfg.get("lr", 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    train_q = [ds[i] for i in splits["train"]]
    val_q = [ds[i] for i in splits["val"]]
    test_q = [ds[i] for i in splits["test"]]

    best_val = float("inf"); best_state = None; history = []
    for ep in range(epochs):
        model.train(); tr_loss = 0.0; t0 = time.time()
        for q in train_q:
            x = q["features"].to(device)           # (M, 4)
            y = q["gt_score"].to(device)
            opt.zero_grad(set_to_none=True)
            scores = model(x).squeeze(-1)
            loss = loss_fn(scores.unsqueeze(0), y.unsqueeze(0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_q))
        val_loss = tr_loss
        if val_q:
            model.eval()
            with torch.no_grad():
                vs = 0.0
                for q in val_q:
                    x = q["features"].to(device)
                    y = q["gt_score"].to(device)
                    scores = model(x).squeeze(-1)
                    vs += float(loss_fn(scores.unsqueeze(0),
                                        y.unsqueeze(0)).item())
                val_loss = vs / len(val_q)
        history.append({"epoch": ep, "train_loss": tr_loss,
                        "val_loss": val_loss, "dt": time.time() - t0})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    def _score_q(q: dict) -> np.ndarray:
        with torch.no_grad():
            x = q["features"].to(device)
            return model(x).squeeze(-1).cpu().numpy()
    agg = report_queries(test_q, _score_q)
    return {"best_val_loss": float(best_val), "history": history, **agg}
