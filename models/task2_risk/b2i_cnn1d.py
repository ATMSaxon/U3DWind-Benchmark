"""B2i: 1D dilated CNN over trajectory sequences."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ._common import load_splits, train_dl_classifier, report, save_summary


class DilatedCNN1D(nn.Module):
    # n_out = 2 emits (classification logit, risk-regression logit). Keeping
    # the two surfaces on separate parameters is what stops the BCE term from
    # dragging the risk estimate to 0/1 (T2-09).
    def __init__(self, in_ch: int = 8, base: int = 32, n_blocks: int = 4,
                 n_out: int = 2):
        super().__init__()
        layers = [nn.Conv1d(in_ch, base, kernel_size=3, padding=1), nn.GELU()]
        ch = base
        for i in range(n_blocks):
            dilation = 2 ** i
            layers += [nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
                       nn.GroupNorm(min(8, ch), ch), nn.GELU(),
                       nn.Conv1d(ch, ch, kernel_size=1), nn.GELU()]
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                   nn.Linear(ch, ch // 2), nn.GELU(),
                                   nn.Linear(ch // 2, n_out))

    def forward(self, x):  # x: (B, 20, 8)
        h = x.transpose(1, 2)        # (B, 8, 20)
        h = self.backbone(h)
        return self.head(h)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    model = DilatedCNN1D(in_ch=8, base=int(cfg.get("base", 32)),
                         n_blocks=int(cfg.get("n_blocks", 4))).to(device)
    preds, risk_hat, risk, meta = train_dl_classifier(model, ds, splits, cfg, device, out_dir)
    m = report(risk, preds, cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "cnn1d", **meta})
    return save_summary(out_dir, m)
