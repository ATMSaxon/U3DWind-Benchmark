"""B2k: Temporal Transformer (6 layers, 8 heads) for trajectory risk."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, train_dl_classifier, report, save_summary


class TemporalTransformer(nn.Module):
    # n_out = 2 emits (classification logit, risk-regression logit); see
    # _common.split_dual_head (T2-09). B2m/B2u1/B2u2 reuse this backbone and
    # split the same two channels.
    def __init__(self, in_ch: int = 8, d_model: int = 128, nhead: int = 8,
                 n_layers: int = 6, ff_mult: int = 4, dropout: float = 0.1,
                 max_len: int = 20, n_out: int = 2):
        super().__init__()
        self.embed = nn.Linear(in_ch, d_model)
        pos = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pos[:, 0::2] = torch.sin(position * div)
        pos[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pos", pos.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=d_model * ff_mult,
                                           dropout=dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.head = nn.Sequential(nn.LayerNorm(d_model),
                                  nn.Linear(d_model, d_model // 2), nn.GELU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(d_model // 2, n_out))

    def forward(self, x):  # (B, 20, 8)
        B = x.shape[0]
        h = self.embed(x) + self.pos[:, : x.shape[1]]
        cls = self.cls.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.encoder(h)
        return self.head(h[:, 0])


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = TemporalTransformer(
        in_ch=8,
        d_model=int(cfg.get("d_model", 128)),
        nhead=int(cfg.get("nhead", 8)),
        n_layers=int(cfg.get("n_layers", 6)),
        ff_mult=int(cfg.get("ff_mult", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)
    preds, risk_hat, risk, meta = train_dl_classifier(model, ds, splits, cfg, device, out_dir)
    m = report(risk, preds, cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "transformer", **meta})
    return save_summary(out_dir, m)
