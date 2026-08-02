"""B2j: Bidirectional LSTM over waypoints."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, train_dl_classifier, report, save_summary


class BiLSTM(nn.Module):
    # n_out = 2 emits (classification logit, risk-regression logit); see
    # _common.split_dual_head (T2-09).
    def __init__(self, in_ch: int = 8, hidden: int = 64, n_layers: int = 2,
                 dropout: float = 0.1, n_out: int = 2):
        super().__init__()
        self.hidden = hidden
        self.lstm = nn.LSTM(in_ch, hidden, num_layers=n_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.proj = nn.Linear(4 * hidden, 2 * hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):  # (B, 20, 8)
        h, _ = self.lstm(x)
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(self.proj(pooled))


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = BiLSTM(in_ch=8,
                   hidden=int(cfg.get("hidden", 64)),
                   n_layers=int(cfg.get("n_layers", 2)),
                   dropout=float(cfg.get("dropout", 0.1))).to(device)
    preds, risk_hat, risk, meta = train_dl_classifier(model, ds, splits, cfg, device, out_dir)
    m = report(risk, preds, cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "bilstm", **meta})
    return save_summary(out_dir, m)
