"""B3p: Graph Attention ranker over a 16-NN geospatial graph.

Sites are connected by a k-NN graph computed from their 3D coordinates
(default k=16). Two GAT-style attention layers propagate features along
the graph, then a per-site MLP head emits the ranking score.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_splits, save_summary, train_dl_ranker, listwise_ce_loss


def _knn_adj(coords: torch.Tensor, k: int) -> torch.Tensor:
    """Return a (M, M) symmetric binary adjacency for the k nearest neighbours."""
    d = torch.cdist(coords, coords)
    k = min(k, coords.shape[0] - 1)
    _, idx = torch.topk(-d, k=k + 1, dim=-1)      # includes self
    A = torch.zeros_like(d)
    rows = torch.arange(coords.shape[0], device=coords.device).unsqueeze(-1).expand_as(idx)
    A[rows, idx] = 1.0
    A = torch.maximum(A, A.t())
    return A


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, n_heads: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads; self.out_dim = out_dim
        self.W = nn.Linear(in_dim, out_dim * n_heads, bias=False)
        self.a_src = nn.Parameter(torch.randn(1, n_heads, out_dim) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(1, n_heads, out_dim) * 0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        h = self.W(x).view(M, self.n_heads, self.out_dim)
        e_src = (h * self.a_src).sum(dim=-1)                  # (M, H)
        e_dst = (h * self.a_dst).sum(dim=-1)                  # (M, H)
        logits = e_src.unsqueeze(1) + e_dst.unsqueeze(0)      # (M, M, H)
        logits = F.leaky_relu(logits, 0.2)
        mask = A.unsqueeze(-1).bool()
        logits = logits.masked_fill(~mask, float("-inf"))
        attn = F.softmax(logits, dim=1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.drop(attn)
        out = torch.einsum("ijh,jhd->ihd", attn, h)           # (M, H, D)
        return out.mean(dim=1)                                # (M, D)


class GATRanker(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 64, n_heads: int = 4,
                 n_layers: int = 2, k: int = 16, dropout: float = 0.0):
        super().__init__()
        self.k = k
        layers = [GATLayer(in_dim, hidden, n_heads=n_heads, dropout=dropout)]
        for _ in range(n_layers - 1):
            layers.append(GATLayer(hidden, hidden, n_heads=n_heads, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, coords: torch.Tensor | None = None
                ) -> torch.Tensor:
        if coords is None:
            raise ValueError("GAT ranker needs coords; pass via adapter.")
        A = _knn_adj(coords, self.k)
        h = x
        for layer in self.layers:
            h = F.gelu(layer(h, A))
        return self.head(h)


class _Adapter(nn.Module):
    """Wrap GATRanker so the shared trainer can call it with just features."""
    def __init__(self, gat: GATRanker):
        super().__init__()
        self.gat = gat
        self._coords: torch.Tensor | None = None

    def set_coords(self, coords: torch.Tensor) -> None:
        self._coords = coords

    def forward(self, x):
        assert self._coords is not None
        return self.gat(x, self._coords)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    gat = GATRanker(
        in_dim=4,
        hidden=int(cfg.get("hidden", 64)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 2)),
        k=int(cfg.get("k", 16)),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)
    adapter = _Adapter(gat).to(device)

    # Inject coords into the adapter via a monkey-patched loss wrapper.
    import time, numpy as np
    from ._common import report_queries
    epochs = int(cfg.get("epochs", 50))
    opt = torch.optim.AdamW(adapter.parameters(),
                            lr=float(cfg.get("lr", 1e-3)), weight_decay=1e-5)
    train_q = [ds[i] for i in splits["train"]]
    val_q = [ds[i] for i in splits["val"]]
    test_q = [ds[i] for i in splits["test"]]
    history = []; best_val = float("inf"); best_state = None
    for ep in range(epochs):
        adapter.train(); tr = 0.0; t0 = time.time()
        for q in train_q:
            x = q["features"].to(device); y = q["gt_score"].to(device)
            coords = q["coords"].to(device)
            adapter.set_coords(coords)
            opt.zero_grad(set_to_none=True)
            scores = adapter(x).squeeze(-1)
            loss = listwise_ce_loss(scores.unsqueeze(0), y.unsqueeze(0))
            loss.backward(); torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step(); tr += float(loss.item())
        tr /= max(1, len(train_q))
        val = tr
        if val_q:
            adapter.eval(); vs = 0.0
            with torch.no_grad():
                for q in val_q:
                    adapter.set_coords(q["coords"].to(device))
                    s = adapter(q["features"].to(device)).squeeze(-1)
                    vs += float(listwise_ce_loss(s.unsqueeze(0),
                                                 q["gt_score"].to(device).unsqueeze(0)).item())
                val = vs / len(val_q)
        history.append({"epoch": ep, "train_loss": tr, "val_loss": val,
                        "dt": time.time() - t0})
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    if best_state is not None:
        adapter.load_state_dict(best_state)
    adapter.eval()

    def _score(q):
        with torch.no_grad():
            adapter.set_coords(q["coords"].to(device))
            return adapter(q["features"].to(device)).squeeze(-1).cpu().numpy()

    m = report_queries(test_q, _score)
    m.update({"baseline": "gat_ranker", "best_val_loss": float(best_val),
              "history": history})
    return save_summary(out_dir, m)
