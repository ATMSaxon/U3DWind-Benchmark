"""B3m: ListMLE (full Plackett-Luce likelihood) listwise ranker.

ListMLE sorts items by the ground-truth ranking, then minimises the
negative log-likelihood of that permutation under the Plackett-Luce model
induced by the model's scores.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, save_summary, train_dl_ranker


class ListMLEMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def listmle_loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Xia et al. 2008 ListMLE. ``scores`` and ``truth`` shape (B, M)."""
    # Sort by ground-truth descending
    order = torch.argsort(truth, dim=-1, descending=True)
    s_sorted = torch.gather(scores, -1, order)
    # Negative log-likelihood of the sorted permutation under Plackett-Luce
    # log P = sum_i [ s_i - logsumexp(s_i, s_{i+1}, ..., s_M) ]
    max_s = s_sorted.max(dim=-1, keepdim=True).values
    exp_s = torch.exp(s_sorted - max_s)
    # Reverse cumulative sum
    cum_rev = torch.flip(torch.cumsum(torch.flip(exp_s, dims=[-1]), dim=-1),
                         dims=[-1])
    log_denom = torch.log(cum_rev + 1e-12) + max_s
    return (log_denom - s_sorted).sum(dim=-1).mean()


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = ListMLEMLP(in_dim=4, hidden=int(cfg.get("hidden", 64))).to(device)
    meta = train_dl_ranker(model, ds, splits, cfg, device, loss_fn=listmle_loss)
    meta.update({"baseline": "listmle"})
    return save_summary(out_dir, meta)
