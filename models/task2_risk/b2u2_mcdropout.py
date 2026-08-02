"""B2u2: MC-Dropout inference on a B2k Temporal Transformer (Task 2 UQ).

Trains a Temporal Transformer (dropout=0.1 in the encoder layers), then at
test time runs K=30 stochastic passes with dropout active. Reports AUC-ROC on
the mean predictive probability plus the mean predictive std as an
uncertainty summary.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._common import (
    batch_features, load_splits, make_dataloaders, report, save_summary,
    split_dual_head,
)
from .b2k_transformer import TemporalTransformer

def _enable_dropout(module: torch.nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    n_passes = int(cfg.get("n_mc_passes", 30))

    model = TemporalTransformer(
        in_ch=8,
        d_model=int(cfg.get("d_model", 128)),
        nhead=int(cfg.get("nhead", 8)),
        n_layers=int(cfg.get("n_layers", 6)),
        ff_mult=int(cfg.get("ff_mult", 4)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)

    tr, va, te = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 5e-4)), weight_decay=1e-5)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    best_state = None; best_val = float("inf"); history = []
    for ep in range(int(cfg.get("epochs", 50))):
        model.train(); tr_loss = 0.0; t0 = time.time()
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
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(tr))
        val_loss = tr_loss
        if len(va) > 0:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for batch in va:
                    x = batch_features(batch).to(device)
                    y = (batch["risk_score"].float().to(device) >= 0.5).float()
                    logit, _ = split_dual_head(model(x))
                    vs += float(F.binary_cross_entropy_with_logits(logit, y).item())
            val_loss = vs / len(va)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
                        "dt": time.time() - t0})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    # Inference with dropout active
    model.eval()
    _enable_dropout(model)  # keep only Dropout layers in train mode

    mean_preds = []; std_preds = []; mean_risk = []; risk = []; inf_times = []
    with torch.no_grad():
        for batch in te:
            x = batch_features(batch).to(device)
            t0 = time.time()
            passes = [split_dual_head(model(x)) for _ in range(n_passes)]
            inf_times.append(time.time() - t0)
            samples = torch.sigmoid(torch.stack([p[0] for p in passes], dim=0))  # (K, B)
            # Both surfaces are averaged over the MC passes (T2-09).
            regs = torch.sigmoid(torch.stack([p[1] for p in passes], dim=0))     # (K, B)
            mean_preds.append(samples.mean(dim=0).cpu().numpy())
            std_preds.append(samples.std(dim=0).cpu().numpy())
            mean_risk.append(regs.mean(dim=0).cpu().numpy())
            risk.append(batch["risk_score"].numpy())
    mean_preds = np.concatenate(mean_preds) if mean_preds else np.zeros(0, dtype="float32")
    std_preds = np.concatenate(std_preds) if std_preds else np.zeros(0, dtype="float32")
    mean_risk = np.concatenate(mean_risk) if mean_risk else None

    risk = np.concatenate(risk) if risk else np.zeros(0, dtype="float32")
    m = report(risk, mean_preds,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=mean_risk)
    m.update({
        "baseline": "transformer_mcdropout",
        "n_mc_passes": n_passes,
        "mc_std_mean": float(np.mean(std_preds)) if len(std_preds) else 0.0,
        "best_val_loss": float(best_val),
        "inference_time_mean_s": float(np.mean(inf_times)) if inf_times else 0.0,
        "history": history,
    })
    return save_summary(out_dir, m)
