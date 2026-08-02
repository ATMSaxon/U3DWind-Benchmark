"""B3o: Set Transformer (Lee et al. 2019).

SAB (Set Attention Block) = multi-head self-attention with residual + MLP.
Here we stack n SAB layers followed by per-element scoring. A PMA head is
also included but used as an auxiliary pooled representation for a
consistency loss (not the main output, since the main task is a per-item
score).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, save_summary, train_dl_ranker, listwise_ce_loss


class MAB(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, Q, K):
        h, _ = self.attn(Q, K, K)
        h = self.norm1(Q + h)
        return self.norm2(h + self.mlp(h))


class SAB(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.mab = MAB(d_model, n_heads, dropout=dropout)

    def forward(self, X):
        return self.mab(X, X)


class PMA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_seeds: int = 1):
        super().__init__()
        self.S = nn.Parameter(torch.randn(1, n_seeds, d_model))
        self.mab = MAB(d_model, n_heads)

    def forward(self, X):
        S = self.S.expand(X.shape[0], -1, -1)
        return self.mab(S, X)


class SetTransformer(nn.Module):
    def __init__(self, in_dim: int = 4, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            [SAB(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.pma = PMA(d_model, n_heads)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):  # (M, F)
        h = self.embed(x).unsqueeze(0)          # (1, M, D)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h[0])                  # (M, 1)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = SetTransformer(
        in_dim=4,
        d_model=int(cfg.get("d_model", 64)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 2)),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)
    meta = train_dl_ranker(model, ds, splits, cfg, device, loss_fn=listwise_ce_loss)
    meta.update({"baseline": "set_transformer"})
    return save_summary(out_dir, meta)
