"""B3n: DeepSets permutation-invariant ranker (Zaheer et al. 2017).

Per-site encoder phi shares weights across all M sites, followed by a
sum-pool global context vector rho(sum phi(x_m)). Each site is scored
using its own phi output concatenated with rho.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, save_summary, train_dl_ranker, listwise_ce_loss


class DeepSets(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64, pool: str = "sum"):
        super().__init__()
        self.pool = pool
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):  # (M, F)
        phi = self.phi(x)                                 # (M, H)
        agg = phi.sum(dim=0) if self.pool == "sum" else phi.mean(dim=0)
        rho = self.rho(agg)                               # (H,)
        rho = rho.unsqueeze(0).expand(phi.shape[0], -1)   # (M, H)
        return self.head(torch.cat([phi, rho], dim=-1))   # (M, 1)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = DeepSets(in_dim=4, hidden=int(cfg.get("hidden", 64)),
                     pool=cfg.get("pool", "sum")).to(device)
    meta = train_dl_ranker(model, ds, splits, cfg, device, loss_fn=listwise_ce_loss)
    meta.update({"baseline": "deepsets", "pool": cfg.get("pool", "sum")})
    return save_summary(out_dir, meta)
