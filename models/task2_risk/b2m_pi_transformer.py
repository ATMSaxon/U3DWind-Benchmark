"""B2m: Physics-informed Transformer.

Transformer backbone as in B2k with two auxiliary regression heads that
predict the B2b (shear integral) and B2c (Richardson fraction) indices
jointly. Auxiliary losses act as physical regularisers.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import (
    load_splits, report, save_summary, batch_features, make_dataloaders,
    split_dual_head,
)
from .b2k_transformer import TemporalTransformer
from .b2b_shear_integral import _score as shear_index
from .b2c_richardson import _score as richardson_index


class PITransformer(nn.Module):
    def __init__(self, base: TemporalTransformer, d_model: int):
        super().__init__()
        self.base = base
        self.aux_shear = nn.Linear(d_model, 1)
        self.aux_ri = nn.Linear(d_model, 1)

    def encode(self, x):
        h = self.base.embed(x) + self.base.pos[:, : x.shape[1]]
        cls = self.base.cls.expand(x.shape[0], -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.base.encoder(h)
        return h[:, 0]

    def forward(self, x):
        z = self.encode(x)
        # The shared backbone head now emits two channels (T2-09): the
        # classification logit and the risk-regression logit.
        logit, reg = split_dual_head(self.base.head(z))
        return logit, reg, self.aux_shear(z), self.aux_ri(z)


def _compute_physical_targets(ds, splits):
    wp = ds.stacked_arrays(splits["train"])
    wp_phys = wp["trajectory"] * ds._norm["wp_scale"].numpy() + ds._norm["wp_center"].numpy()
    wind_phys = wp["wind_along_path"] * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
    shear_targets = np.array([shear_index(w, u) for w, u in zip(wp_phys, wind_phys)])
    ri_targets = np.array([richardson_index(w, u, 1e-4) for w, u in zip(wp_phys, wind_phys)])
    return float(shear_targets.mean()), float(shear_targets.std() + 1e-3), \
           float(ri_targets.mean()), float(ri_targets.std() + 1e-3)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    d_model = int(cfg.get("d_model", 128))
    base = TemporalTransformer(in_ch=8, d_model=d_model,
                               nhead=int(cfg.get("nhead", 8)),
                               n_layers=int(cfg.get("n_layers", 6)),
                               dropout=float(cfg.get("dropout", 0.1))).to(device)
    model = PITransformer(base, d_model).to(device)

    # compute per-sample physical targets on the fly via raw (de-normalised) values
    s_mu, s_sd, r_mu, r_sd = _compute_physical_targets(ds, splits)

    tr, va, te = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=1e-5)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    lam_shear = float(cfg.get("lambda_shear", 0.1))
    lam_ri = float(cfg.get("lambda_ri", 0.1))

    def physical_targets(batch):
        wp_phys = batch["trajectory"].numpy() * ds._norm["wp_scale"].numpy() + ds._norm["wp_center"].numpy()
        wind_phys = batch["wind_along_path"].numpy() * ds._norm["wind_std"].numpy() + ds._norm["wind_mean"].numpy()
        sh = np.array([shear_index(w, u) for w, u in zip(wp_phys, wind_phys)])
        ri = np.array([richardson_index(w, u, 1e-4) for w, u in zip(wp_phys, wind_phys)])
        return ((sh - s_mu) / s_sd).astype("float32"), ((ri - r_mu) / r_sd).astype("float32")

    best_val = float("inf"); best_state = None; history = []
    epochs = int(cfg.get("epochs", 50))
    for ep in range(epochs):
        model.train(); tr_loss = 0.0; t0 = time.time()
        for batch in tr:
            x = batch_features(batch).to(device)
            y = (batch["risk_score"].float().to(device) >= 0.5).float()
            r_score = batch["risk_score"].float().to(device)
            sh_n, ri_n = physical_targets(batch)
            sh_t = torch.from_numpy(sh_n).float().to(device)
            ri_t = torch.from_numpy(ri_n).float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logit, reg, sh_p, ri_p = model(x)
                sh_p = sh_p.squeeze(-1); ri_p = ri_p.squeeze(-1)
                main = F.binary_cross_entropy_with_logits(logit, y) + \
                       0.5 * F.mse_loss(torch.sigmoid(reg), r_score)
                aux = lam_shear * F.mse_loss(sh_p, sh_t) + lam_ri * F.mse_loss(ri_p, ri_t)
                loss = main + aux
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
                    logit, _, _, _ = model(x)
                    vs += float(F.binary_cross_entropy_with_logits(logit, y).item())
            val_loss = vs / len(va)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
                        "dt": time.time() - t0})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    preds, risk_hat, risk, inf_times = [], [], [], []
    with torch.no_grad():
        for batch in te:
            x = batch_features(batch).to(device)
            t0 = time.time()
            logit, reg, _, _ = model(x)
            inf_times.append(time.time() - t0)
            preds.append(torch.sigmoid(logit).cpu().numpy())
            risk_hat.append(torch.sigmoid(reg).cpu().numpy())
            risk.append(batch["risk_score"].numpy())

    preds = np.concatenate(preds); risk = np.concatenate(risk)
    risk_hat = np.concatenate(risk_hat)
    m = report(risk, preds, cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({
        "baseline": "pi_transformer",
        "best_val_loss": float(best_val),
        "inference_time_mean_s": float(np.mean(inf_times)) if inf_times else 0.0,
        "history": history,
    })
    return save_summary(out_dir, m)
