"""B2u1: Deep ensemble of 5 Temporal Transformers (Task 2 UQ variant).

Trains (or reuses) 5 independent Temporal Transformer members with different
seeds, averages their sigmoid scores at test time, and reports the ensemble
predictive std as an uncertainty signal.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from ._common import (
    batch_features, load_splits, make_dataloaders, report, save_summary,
    split_dual_head,
)
from .b2k_transformer import TemporalTransformer

def _train_single_member(cfg, ds, splits, device, seed: int) -> TemporalTransformer:
    torch.manual_seed(seed)
    model = TemporalTransformer(
        in_ch=8,
        d_model=int(cfg.get("d_model", 128)),
        nhead=int(cfg.get("nhead", 8)),
        n_layers=int(cfg.get("n_layers", 6)),
        ff_mult=int(cfg.get("ff_mult", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)
    tr, va, _ = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 5e-4)), weight_decay=1e-5)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    best_state = None; best_val = float("inf")
    for _ep in range(int(cfg.get("epochs", 50))):
        model.train()
        for batch in tr:
            x = batch_features(batch).to(device)
            y = (batch["risk_score"].float().to(device) >= 0.5).float()
            r = batch["risk_score"].float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logit, reg = split_dual_head(model(x))
                loss = F.binary_cross_entropy_with_logits(logit, y) + \
                       0.5 * F.mse_loss(torch.sigmoid(reg), r)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        if len(va) > 0:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for batch in va:
                    x = batch_features(batch).to(device)
                    y = (batch["risk_score"].float().to(device) >= 0.5).float()
                    logit, _ = split_dual_head(model(x))
                    vs += float(F.binary_cross_entropy_with_logits(logit, y).item())
            vs /= len(va)
            if vs < best_val:
                best_val = vs
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model

def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    n_members = int(cfg.get("n_members", 5))

    # Train n_members independent transformers
    members: List[TemporalTransformer] = []
    t0 = time.time()
    for m in range(n_members):
        members.append(_train_single_member(cfg, ds, splits, device, seed=seed * 100 + m))
    train_time = time.time() - t0

    _, _, te = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    preds_all = []
    risk = []; inf_times = []
    with torch.no_grad():
        for batch in te:
            x = batch_features(batch).to(device)
            ts = time.time()
            outs = [split_dual_head(mm(x)) for mm in members]
            inf_times.append(time.time() - ts)
            probs = torch.sigmoid(torch.stack([o[0] for o in outs], dim=0))   # (M, B)
            # The ensemble averages both surfaces, so the reported risk
            # estimate is the members' mean risk head, not their mean
            # probability (T2-09).
            regs = torch.sigmoid(torch.stack([o[1] for o in outs], dim=0))    # (M, B)
            preds_all.append((probs.mean(dim=0).cpu().numpy(),
                              probs.std(dim=0).cpu().numpy(),
                              regs.mean(dim=0).cpu().numpy()))
            risk.append(batch["risk_score"].numpy())
    mean_preds = np.concatenate([p[0] for p in preds_all])
    std_preds = np.concatenate([p[1] for p in preds_all])
    mean_risk_hat = np.concatenate([p[2] for p in preds_all])
    risk = np.concatenate(risk) if risk else np.zeros(0, dtype="float32")
    m = report(risk, mean_preds,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=mean_risk_hat)
    m.update({
        "baseline": "transformer_ensemble",
        "n_members": n_members,
        "ensemble_std_mean": float(np.mean(std_preds)),
        "train_time_s": float(train_time),
        "inference_time_mean_s": float(np.mean(inf_times)) if inf_times else 0.0,
    })
    return save_summary(out_dir, m)
