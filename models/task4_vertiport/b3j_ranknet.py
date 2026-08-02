"""B3j: RankNet pairwise neural ranker.

A 3-layer MLP scores each site independently. At training time we sample
random site pairs within a query and optimise the classic Burges RankNet
cross-entropy objective on the score differences.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_splits, save_summary, report_queries


class RankNetMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _pairwise_loss(scores: torch.Tensor, truth: torch.Tensor,
                   n_pairs: int) -> torch.Tensor:
    M = scores.shape[0]
    i = torch.randint(0, M, (n_pairs,), device=scores.device)
    j = torch.randint(0, M, (n_pairs,), device=scores.device)
    s_diff = scores[i] - scores[j]
    y_diff = (truth[i] > truth[j]).float() - (truth[i] < truth[j]).float()
    # Map {-1, 0, 1} -> {0, 0.5, 1} as RankNet target.
    target = 0.5 * (1.0 + y_diff)
    return F.binary_cross_entropy_with_logits(s_diff, target)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = RankNetMLP(in_dim=4, hidden=int(cfg.get("hidden", 64))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)),
                            weight_decay=1e-5)
    n_pairs = int(cfg.get("n_pairs", 256))
    train_q = [ds[i] for i in splits["train"]]
    val_q = [ds[i] for i in splits["val"]]
    test_q = [ds[i] for i in splits["test"]]
    epochs = int(cfg.get("epochs", 50))
    history = []; best_val = float("inf"); best_state = None
    for ep in range(epochs):
        model.train(); tr = 0.0; t0 = time.time()
        for q in train_q:
            x = q["features"].to(device); y = q["gt_score"].to(device)
            opt.zero_grad(set_to_none=True)
            scores = model(x).squeeze(-1)
            loss = _pairwise_loss(scores, y, n_pairs)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tr += float(loss.item())
        tr /= max(1, len(train_q))
        val = tr
        if val_q:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for q in val_q:
                    s = model(q["features"].to(device)).squeeze(-1)
                    vs += float(_pairwise_loss(s, q["gt_score"].to(device), n_pairs).item())
                val = vs / len(val_q)
        history.append({"epoch": ep, "train_loss": tr, "val_loss": val,
                        "dt": time.time() - t0})
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    def _score(q):
        with torch.no_grad():
            return model(q["features"].to(device)).squeeze(-1).cpu().numpy()
    m = report_queries(test_q, _score)
    m.update({"baseline": "ranknet", "best_val_loss": float(best_val),
              "history": history})
    return save_summary(out_dir, m)
