"""B2n: Field-conditioned model. A small 3D UNet encodes the LAAT wind volume
per case; trajectory tokens cross-attend to encoder features. Multi-task head
predicts risk score (regression) + label (classification).

To keep batch behaviour fast we:
    - precompute a *case-level* encoder output once per epoch for every unique
      case_id touched by the batch
    - cross-attend trajectory tokens to the (flattened) encoder feature map.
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
)


class _HalvePool3d(nn.Module):
    """Halve every spatial dimension that still has room to be halved.

    The observed volume is far flatter than it is wide (31 vertical levels
    against roughly 900 horizontal cells at 40 m spacing), so a uniform 2x
    pool drives the vertical axis to zero cells several stages before the
    horizontal ones and torch aborts with "output size is too small".
    """

    def forward(self, v):
        k = tuple(2 if s >= 2 else 1 for s in v.shape[-3:])
        return F.max_pool3d(v, kernel_size=k, stride=k)


class Field3DEncoder(nn.Module):
    """Very small 3D UNet encoder: 4 input ch -> d_model features (downsampled)."""

    def __init__(self, in_ch: int = 4, base: int = 16, depth: int = 3, d_model: int = 128):
        super().__init__()
        chans = [base * (2 ** i) for i in range(depth + 1)]
        blocks = [nn.Sequential(nn.Conv3d(in_ch, chans[0], 3, padding=1), nn.GroupNorm(8, chans[0]), nn.SiLU())]
        for i in range(depth):
            blocks += [
                _HalvePool3d(),
                nn.Sequential(nn.Conv3d(chans[i], chans[i + 1], 3, padding=1),
                              nn.GroupNorm(min(8, chans[i + 1]), chans[i + 1]), nn.SiLU()),
            ]
        self.enc = nn.Sequential(*blocks)
        self.proj = nn.Conv3d(chans[-1], d_model, 1)

    def forward(self, v):  # (B, C, Z, Y, X)
        return self.proj(self.enc(v))


class FieldConditioned(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, ff: int = 256, n_layers: int = 3,
                 traj_in: int = 8, max_len: int = 20):
        super().__init__()
        self.encoder = Field3DEncoder(in_ch=4, base=16, depth=3, d_model=d_model)
        self.traj_embed = nn.Linear(traj_in, d_model)
        layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                            dim_feedforward=ff, batch_first=True,
                                            activation="gelu", norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.head_cls = nn.Linear(d_model, 1)
        self.head_reg = nn.Linear(d_model, 1)

    def forward(self, traj_feats: torch.Tensor, field_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.traj_embed(traj_feats) + self.pos[:, : traj_feats.size(1)]
        h = self.decoder(h, field_tokens)
        pooled = h.mean(dim=1)
        return self.head_cls(pooled), self.head_reg(pooled)


def pooled_field_cache(ds, device: torch.device, downsample: int,
                       budget_gb: float = 8.0) -> tuple[dict[str, torch.Tensor], bool]:
    """Pool every case volume once and hold the result on the accelerator.

    ``avg_pool3d`` at a fixed kernel is parameter free, so hoisting it out of
    the training loop is exactly equivalent to running it per batch. It is also
    where the wall clock was going. The raw volumes sit in host RAM at roughly a
    quarter of a gigabyte each, and the old inner loop copied one across PCIe
    and pooled it once per *sample*, tens of thousands of times an epoch. A
    stack dump of the live job measured 65 min/epoch against a 50 epoch budget,
    i.e. 54 hours for one seed. Pooling is a 64x volume reduction, so the whole
    corpus fits on the card and only ``model.encoder`` stays in the loop, which
    is the part that has to see live parameters.

    Returns the cache and whether it lives on ``device``.
    """
    on_device = True
    total = 0
    for ci in range(len(ds.cases)):
        fvol = ds._case_data[ci].get("field_volume")
        if fvol is not None:
            total += fvol.numel() * 4 // (downsample ** 3)
    if total > budget_gb * (1024 ** 3):
        on_device = False
    cache: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for ci, case in enumerate(ds.cases):
            fvol = ds._case_data[ci].get("field_volume")
            if fvol is None:
                cache[case["case_id"]] = None
                continue
            # Adaptive pooling to a fixed (16, 32, 32) grid: the two cities'
            # volumes differ in extent (Shanghai 872x1122 vs HongKong 647x776),
            # so a fixed-kernel pool yields city-dependent token counts and
            # torch.cat over a mixed batch fails. (16, 32, 32) is the shape the
            # field-blind zero fallback already assumes.
            p = F.adaptive_avg_pool3d(fvol.unsqueeze(0).to(device),
                                      (16, 32, 32)).squeeze(0)
            cache[case["case_id"]] = p if on_device else p.cpu()
    return cache, on_device


def field_blind_case_ids(pooled: dict) -> list[str]:
    """Cases with no cached ``field_volume``, i.e. served a zero volume.

    This baseline is "field conditioned": a case whose volume never made it
    into the cache is scored from an all-zero field, so it is running blind on
    exactly the input the model is named after. That used to happen silently.
    The count goes into summary.json (``field_blind_cases``) so a degraded run
    is visible in the table rather than only in the wall clock.
    """
    return sorted(cid for cid, v in pooled.items() if v is None)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_splits(cfg, split, held_out_city, seed)
    d_model = int(cfg.get("d_model", 128))
    model = FieldConditioned(d_model=d_model,
                             nhead=int(cfg.get("nhead", 4)),
                             ff=int(cfg.get("ff", 256)),
                             n_layers=int(cfg.get("n_layers", 3))).to(device)
    tr, va, te = make_dataloaders(ds, splits, batch_size=int(cfg.get("batch_size", 32)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=1e-5)
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    # Each epoch we re-encode case volumes to keep parameters live. Only the
    # encoder pass belongs in the loop; the fixed avg-pool is hoisted out.
    downsample = int(cfg.get("field_downsample", 4))
    pooled, pooled_on_device = pooled_field_cache(ds, device, downsample)
    # The old inner loop resolved an unknown case_id to ``ds.cases[0]`` via
    # ``next(..., 0)``. Nothing in the corpus triggers that, but keep the same
    # fallback so this stays a pure speed change.
    fallback = pooled.get(ds.cases[0]["case_id"]) if ds.cases else None
    zero_vol = torch.zeros(4, 16, 32, 32, device=device)
    # Substituting a zero volume is a degradation, not a default: it makes a
    # "field conditioned" prediction field blind. Count it, name the cases, and
    # say so on stdout, so a run that scored half its corpus from zeros cannot
    # look like a clean one in the table.
    blind_ids = field_blind_case_ids(pooled)
    blind_seen: set[str] = set()
    if blind_ids:
        print(f"[field_conditioned] WARNING {len(blind_ids)} of {len(pooled)} case(s) "
              f"have no cached field_volume and will be scored from a zero field: "
              f"{blind_ids[:8]}{' ...' if len(blind_ids) > 8 else ''}", flush=True)

    def pack_fields(batch):
        # Build tokens per case on-the-fly using the current encoder state.
        cache: dict[str, torch.Tensor] = {}
        tokens = []
        for cid in batch["case_id"]:
            if cid not in cache:
                fvol = pooled.get(cid, fallback)
                if fvol is None:
                    fvol = zero_vol
                    blind_seen.add(cid)
                elif not pooled_on_device:
                    fvol = fvol.to(device, non_blocking=True)
                t = model.encoder(fvol.unsqueeze(0))       # (1, d, Z', Y', X')
                t = t.view(1, d_model, -1).transpose(1, 2)  # (1, N, d)
                cache[cid] = t
            tokens.append(cache[cid])
        return torch.cat(tokens, dim=0)

    best_val = float("inf"); best_state = None; history = []
    epochs = int(cfg.get("epochs", 50))
    for ep in range(epochs):
        model.train(); tr_loss = 0.0; t0 = time.time()
        for batch in tr:
            x = batch_features(batch).to(device)
            y = (batch["risk_score"].float().to(device) >= 0.5).float()
            r = batch["risk_score"].float().to(device)
            tokens = pack_fields(batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logit, regr = model(x, tokens)
                logit = logit.squeeze(-1); regr = regr.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logit, y) + F.mse_loss(torch.sigmoid(regr), r)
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
                    tokens = pack_fields(batch)
                    logit, _ = model(x, tokens); logit = logit.squeeze(-1)
                    vs += float(F.binary_cross_entropy_with_logits(logit, y).item())
            val_loss = vs / len(va)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss,
                        "dt": time.time() - t0})
        # Nothing reached disk until the run finished, so a job that needed two
        # days looked identical to a hung one. Print per epoch instead.
        print(f"[field_conditioned] ep={ep} train={tr_loss:.4f} val={val_loss:.4f} "
              f"dt={time.time() - t0:.1f}s", flush=True)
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
            tokens = pack_fields(batch)
            t0 = time.time()
            logit, regr = model(x, tokens)
            inf_times.append(time.time() - t0)
            preds.append(torch.sigmoid(logit.squeeze(-1)).cpu().numpy())
            # head_reg is the head the MSE term trains against risk_score, so
            # sigmoid(regr) is this model's estimate of R (T2-09). The old code
            # trained it and then threw it away, reporting the classification
            # probability in the MAE column instead.
            risk_hat.append(torch.sigmoid(regr.squeeze(-1)).cpu().numpy())
            risk.append(batch["risk_score"].numpy())

    preds = np.concatenate(preds); risk = np.concatenate(risk)
    risk_hat = np.concatenate(risk_hat)
    m = report(risk, preds, cost_miss=cfg.get("cost_miss", 10.0),
               cost_fa=cfg.get("cost_fa", 1.0),
               output_kind="probability", risk_estimate=risk_hat)
    m.update({"baseline": "field_conditioned", "best_val_loss": float(best_val),
              "inference_time_mean_s": float(np.mean(inf_times)) if inf_times else 0.0,
              # Machine-readable degradation: how many cases this run had to
              # score from a zero field, and how many of them it actually met.
              "field_blind_cases": len(blind_ids),
              "field_blind_cases_used": len(blind_seen),
              "field_blind_case_ids": blind_ids[:32],
              "n_cases_total": len(pooled),
              "history": history})
    if blind_ids:
        # Named apart from report()'s degenerate_reason, which is about a
        # constant score vector; this one is about a missing input.
        m["field_blind_reason"] = (
            f"{len(blind_ids)} of {len(pooled)} cases carried no field_volume and "
            f"were conditioned on a zero field")
    return save_summary(out_dir, m)
