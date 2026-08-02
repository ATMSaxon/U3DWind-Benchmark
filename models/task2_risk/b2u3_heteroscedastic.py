"""B2u3: Heteroscedastic variant of B2n field-conditioned transformer.

Two-head output: (mu, log_var). ``mu`` IS the risk regression: it is trained
by a Gaussian NLL directly against the continuous ``risk_score`` target,

    L = 0.5 * (y - mu)^2 / exp(log_var) + 0.5 * log_var

so it already lives on the [0, 1] risk scale.

T2-02/T2-09 correction. The previous version reported ``sigmoid(mu)`` as the
prediction. Since mu is already on the risk scale, that extra squashing is a
pure bias: sigmoid maps the observed risk band [0.38, 0.65] onto
[0.594, 0.657], which by itself accounted for the whole of the reported MAE
(u03 0.2105 = sigmoid(0.3835) - 0.3835, u06 0.0776, u09 0.0109) and for the
contradiction of AUC 1.0000 with Brier 0.2027 and expected cost 0.3349, since
sigmoid pushed every u03 trajectory above 0.5. The residual |mu - risk| was
under 0.005.

This version keeps the two surfaces separate:

    risk estimate  = clamp(mu, 0, 1)
    probability    = P(risk >= tau) = Phi((mu - tau) / sigma), sigma = exp(logvar/2)

The probability now comes from the model's own predictive Gaussian rather
than from a squashing function, so log_var actually influences the binary
decision instead of only being logged. The auxiliary
``BCE(mu, binary)`` term of the old loss is gone: it treated mu as a logit
while the NLL treated it as a risk value, which is the same confusion at
training time.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.special import erf

from ._common import (
    DEFAULT_BINARY_THRESHOLD, batch_features, load_splits, make_dataloaders,
    report, save_summary,
)
from .b2n_field_conditioned import Field3DEncoder, pooled_field_cache

class HeteroscedasticFieldCond(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, ff: int = 256,
                 n_layers: int = 3, traj_in: int = 8, max_len: int = 20):
        super().__init__()
        self.encoder = Field3DEncoder(in_ch=4, base=16, depth=3, d_model=d_model)
        self.traj_embed = nn.Linear(traj_in, d_model)
        layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=ff, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.head_mu = nn.Linear(d_model, 1)
        self.head_logvar = nn.Linear(d_model, 1)

    def forward(self, traj_feats, field_tokens):
        h = self.traj_embed(traj_feats) + self.pos[:, : traj_feats.size(1)]
        h = self.decoder(h, field_tokens)
        pooled = h.mean(dim=1)
        mu = self.head_mu(pooled).squeeze(-1)
        logvar = self.head_logvar(pooled).squeeze(-1)
        logvar = torch.clamp(logvar, -6.0, 4.0)
        return mu, logvar

def _pack_fields(batch, pooled, model, device, d_model, on_device, fallback):
    """Encode one batch. The fixed avg-pool is hoisted into ``pooled``.

    See ``b2n_field_conditioned.pooled_field_cache``: pooling per sample meant
    copying a quarter-gigabyte volume over PCIe tens of thousands of times an
    epoch, which is what put this baseline on a two-day trajectory.
    """
    cache = {}
    tokens = []
    for cid in batch["case_id"]:
        if cid not in cache:
            fvol = pooled.get(cid, fallback)
            if fvol is None:
                fvol = torch.zeros(4, 16, 32, 32, device=device)
            elif not on_device:
                fvol = fvol.to(device, non_blocking=True)
            t = model.encoder(fvol.unsqueeze(0))
            t = t.view(1, d_model, -1).transpose(1, 2)
            cache[cid] = t
        tokens.append(cache[cid])
    return torch.cat(tokens, dim=0)

def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    d_model = int(cfg.get("d_model", 128))
    downsample = int(cfg.get("field_downsample", 4))
    model = HeteroscedasticFieldCond(
        d_model=d_model,
        nhead=int(cfg.get("nhead", 4)),
        ff=int(cfg.get("ff", 256)),
        n_layers=int(cfg.get("n_layers", 3)),
    ).to(device)
    tr, va, te = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 5e-4)), weight_decay=1e-5)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    pooled, pooled_on_device = pooled_field_cache(ds, device, downsample)
    fallback = pooled.get(ds.cases[0]["case_id"]) if ds.cases else None

    def gauss_nll(mu, logvar, y):
        return 0.5 * ((y - mu) ** 2 / torch.exp(logvar) + logvar).mean()

    best_val = float("inf"); best_state = None; history = []
    for ep in range(int(cfg.get("epochs", 50))):
        model.train(); tr_loss = 0.0; t0 = time.time()
        for batch in tr:
            x = batch_features(batch).to(device)
            y = batch["risk_score"].float().to(device)
            tokens = _pack_fields(batch, pooled, model, device, d_model, pooled_on_device, fallback)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                mu, logvar = model(x, tokens)
                # NLL only. The old 0.1 * BCE(mu, binary) term read mu as a
                # logit while the NLL read it as a risk value.
                loss = gauss_nll(mu, logvar, y)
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
                    y = batch["risk_score"].float().to(device)
                    tokens = _pack_fields(batch, pooled, model, device, d_model, pooled_on_device, fallback)
                    mu, logvar = model(x, tokens)
                    vs += float(gauss_nll(mu, logvar, y).item())
            val_loss = vs / len(va)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
                        "dt": time.time() - t0})
        print(f"[fc_heteroscedastic] ep={ep} train={tr_loss:.4f} val={val_loss:.4f} "
              f"dt={time.time() - t0:.1f}s", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    mus, risk, logvars, inf_times = [], [], [], []
    with torch.no_grad():
        for batch in te:
            x = batch_features(batch).to(device)
            tokens = _pack_fields(batch, pooled, model, device, d_model, pooled_on_device, fallback)
            t0 = time.time()
            mu, logvar = model(x, tokens)
            inf_times.append(time.time() - t0)
            mus.append(mu.float().cpu().numpy())
            logvars.append(logvar.float().cpu().numpy())
            risk.append(batch["risk_score"].numpy())
    mus = np.concatenate(mus) if mus else np.zeros(0, dtype="float32")
    risk = np.concatenate(risk) if risk else np.zeros(0, dtype="float32")
    logvars = np.concatenate(logvars) if len(logvars) else np.zeros(0, dtype="float32")

    # The operating point of the predictive-Gaussian probability must be the
    # same threshold the binary metrics are computed at, so it is read from the
    # config rather than hardcoded; report() then receives the identical value.
    tau = float(cfg.get("binary_threshold", DEFAULT_BINARY_THRESHOLD))
    sigma = np.exp(0.5 * logvars)
    # P(risk >= tau) under the predictive Gaussian N(mu, sigma^2).
    probs = 0.5 * (1.0 - erf((tau - mus) / (np.maximum(sigma, 1e-6) * math.sqrt(2.0))))
    risk_hat = np.clip(mus, 0.0, 1.0)

    m = report(risk, probs,
               cost_miss=cfg.get("cost_miss", 10.0), cost_fa=cfg.get("cost_fa", 1.0),
               binary_threshold=tau,
               output_kind="probability", risk_estimate=risk_hat)
    m.update({
        "baseline": "field_conditioned_heteroscedastic",
        "probability_from": "predictive_gaussian_cdf",
        "aleatoric_sigma_mean": float(np.mean(sigma)) if len(sigma) else 0.0,
        "logvar_mean": float(np.mean(logvars)) if len(logvars) else 0.0,
        "mu_mean": float(np.mean(mus)) if len(mus) else 0.0,
        "best_val_loss": float(best_val),
        "inference_time_mean_s": float(np.mean(inf_times)) if inf_times else 0.0,
        "history": history,
    })
    return save_summary(out_dir, m)
