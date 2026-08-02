"""B2l: GraphSAGE over the corridor graph.

Corridor graph: waypoints are nodes, edges connect consecutive waypoints and
also k-NN neighbours (k=3) by 3D distance. Node features = (position, wind,
tke, shear). Two GraphSAGE layers + mean-pool -> MLP head.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_splits, train_dl_classifier, report, save_summary, batch_features


def _build_adj(B: int, T: int, knn: int = 3) -> torch.Tensor:
    """Static adjacency: forward/backward neighbours + constant k-NN indices.
    Returns a (T, T) row-stochastic adjacency (shared across batch).
    """
    A = torch.zeros(T, T)
    for t in range(T):
        A[t, t] = 1.0
        if t > 0: A[t, t - 1] = 1.0
        if t < T - 1: A[t, t + 1] = 1.0
        for d in range(2, 2 + knn):
            if t - d >= 0: A[t, t - d] = 1.0
            if t + d < T: A[t, t + d] = 1.0
    A = A / A.sum(dim=-1, keepdim=True)
    return A


class SAGEConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.lin_self = nn.Linear(in_ch, out_ch)
        self.lin_nbr = nn.Linear(in_ch, out_ch)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        nbr = torch.einsum("ij,bjd->bid", A, x)
        return F.gelu(self.lin_self(x) + self.lin_nbr(nbr))


class GraphSAGE(nn.Module):
    # n_out = 2 emits (classification logit, risk-regression logit); see
    # _common.split_dual_head (T2-09).
    def __init__(self, in_ch: int = 8, hidden: int = 64, n_layers: int = 2,
                 T: int = 20, n_out: int = 2):
        super().__init__()
        self.register_buffer("A", _build_adj(1, T))
        layers = [SAGEConv(in_ch, hidden)]
        for _ in range(n_layers - 1):
            layers.append(SAGEConv(hidden, hidden))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, n_out))

    def forward(self, x):  # (B, 20, 8)
        h = x
        for layer in self.layers:
            h = layer(h, self.A)
        pooled = h.mean(dim=1)
        return self.head(pooled)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = GraphSAGE(in_ch=8, hidden=int(cfg.get("hidden", 64)),
                      n_layers=int(cfg.get("n_layers", 2))).to(device)
    preds, risk_hat, risk, meta = train_dl_classifier(model, ds, splits, cfg, device, out_dir)
    m = report(risk, preds, cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "graphsage", **meta})
    return save_summary(out_dir, m)
