"""B3u1: Ensemble of 5 Set Transformer models with Borda rank aggregation.

Train 5 Set Transformers with different seeds, then aggregate their per-site
rankings via Borda count (each model contributes a rank; final score = sum
of ranks, lower = better, so we negate to keep "higher is better").
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ._common import load_splits, save_summary, report_queries, train_dl_ranker, listwise_ce_loss
from .b3o_set_transformer import SetTransformer


def _borda_scores(rank_lists: list[np.ndarray]) -> np.ndarray:
    """rank_lists[i] is a permutation of indices best-first produced by model i.
    Borda returns an aggregated score where higher=better."""
    M = len(rank_lists[0])
    borda = np.zeros(M, dtype="float64")
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks):
            borda[int(idx)] += (M - rank)
    return borda / len(rank_lists)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    n_members = int(cfg.get("n_members", 5))
    members: list[SetTransformer] = []
    per_member_summaries = []
    t0 = time.time()
    for m_idx in range(n_members):
        torch.manual_seed(seed + 100 * m_idx)
        model = SetTransformer(
            in_dim=4,
            d_model=int(cfg.get("d_model", 64)),
            n_heads=int(cfg.get("n_heads", 4)),
            n_layers=int(cfg.get("n_layers", 2)),
            dropout=float(cfg.get("dropout", 0.0)),
        ).to(device)
        _meta = train_dl_ranker(model, ds, splits, cfg, device,
                                loss_fn=listwise_ce_loss)
        per_member_summaries.append({"member": m_idx,
                                     "best_val_loss": _meta["best_val_loss"]})
        members.append(model)

    def ensemble_scorer(q: dict) -> np.ndarray:
        x = q["features"].to(device)
        rank_lists = []
        for model in members:
            model.eval()
            with torch.no_grad():
                s = model(x).squeeze(-1).cpu().numpy()
            rank_lists.append(np.argsort(-s))
        return _borda_scores(rank_lists)

    test_q = [ds[i] for i in splits["test"]]
    m = report_queries(test_q, ensemble_scorer)
    m.update({"baseline": "ensemble_borda", "n_members": n_members,
              "members": per_member_summaries,
              "fit_time_s": float(time.time() - t0)})
    return save_summary(out_dir, m)
