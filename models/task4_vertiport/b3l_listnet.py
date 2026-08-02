"""B3l: ListNet listwise ranker (top-one Plackett-Luce softmax).

Uses the shared ``listwise_ce_loss`` implemented in ``_common.py`` which is
exactly the Cao et al. 2007 ListNet top-1 loss.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, save_summary, train_dl_ranker, listwise_ce_loss


class ListNetMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = ListNetMLP(in_dim=4, hidden=int(cfg.get("hidden", 64))).to(device)
    meta = train_dl_ranker(model, ds, splits, cfg, device, loss_fn=listwise_ce_loss)
    meta.update({"baseline": "listnet"})
    return save_summary(out_dir, meta)
