"""b5f: Wind-aware FNO with multi-band SPL output.

Reference: paper Sec 4.5 row 6. Minimal 2D FNO that consumes the geometry
image plus slab-mean wind and predicts the per-band SPL stack, then aggregates
to dB(A). The spectral conv layers preserve global structure of the SPL field
which is the dominant mode of the upwind/downwind asymmetric pattern.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.task5_acoustic import (a_weighted_spl, F_BANDS_HZ,
                                   DEFAULT_LW_DBA, DEFAULT_SRC_Z_RR)
from models.task5_noise._common import load_task5, evaluate_on_split, save_summary
from models.task5_noise.b5c_unet2d_blind import _input_image


class _SpectralConv2d(nn.Module):
    def __init__(self, c_in: int, c_out: int, modes: int = 12):
        super().__init__()
        self.modes = int(modes)
        scale = 1.0 / (c_in * c_out)
        self.weight = nn.Parameter(scale * torch.randn(c_in, c_out, modes, modes,
                                                        dtype=torch.cfloat))

    def forward(self, x):
        B, C, Y, X = x.shape
        ft = torch.fft.rfft2(x, norm="ortho")
        out = torch.zeros(B, self.weight.shape[1], Y, X // 2 + 1,
                           dtype=torch.cfloat, device=x.device)
        m = self.modes
        out[:, :, :m, :m] = torch.einsum(
            "bcyx,coyx->boyx", ft[:, :, :m, :m], self.weight)
        return torch.fft.irfft2(out, s=(Y, X), norm="ortho")


class _FNO2D(nn.Module):
    def __init__(self, c_in: int = 7, c_out: int = 9,
                 hidden: int = 24, modes: int = 12, layers: int = 3):
        super().__init__()
        self.lift = nn.Conv2d(c_in, hidden, 1)
        self.spectral = nn.ModuleList(
            [_SpectralConv2d(hidden, hidden, modes) for _ in range(layers)])
        self.local = nn.ModuleList(
            [nn.Conv2d(hidden, hidden, 1) for _ in range(layers)])
        self.act = nn.GELU()
        self.proj = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, c_out, 1))

    def forward(self, x):
        h = self.lift(x)
        for s, l in zip(self.spectral, self.local):
            h = self.act(s(h) + l(h))
        return self.proj(h)


def _slab_input(sample: dict, geom_in: torch.Tensor) -> torch.Tensor:
    field = np.asarray(sample["field"], dtype=np.float32)
    su = field[0].mean(axis=0) / 6.0
    sv = field[1].mean(axis=0) / 6.0
    sw = field[2].mean(axis=0) / 6.0
    extra = torch.from_numpy(np.stack([su, sv, sw]))
    return torch.cat([geom_in, extra], dim=0)


def _no_wind_input(x: torch.Tensor) -> torch.Tensor:
    """Same input with the three slab-wind channels (the last three) zeroed.

    A second forward pass on this gives the model's own still-air prediction,
    which is the only correct subtrahend for the wind delta. Subtracting an
    analytic free field instead put a 10+ dB building term into a metric meant
    to score a ~1 dB wind term.

    Caveat stamped into the summary as ``still_air_pass_out_of_distribution``:
    an all-zero slab wind never occurs in training, so this pass is an
    extrapolation rather than an interpolation of the training distribution.
    """
    out = x.clone()
    out[:, -3:] = 0.0
    return out


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    src_z_m = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    lw_dba = float(cfg.get("lw_dba", DEFAULT_LW_DBA))
    epochs = int(cfg.get("epochs", 25))
    lr = float(cfg.get("lr", 1e-3))
    modes = int(cfg.get("modes", 12))
    n_band = len(F_BANDS_HZ)

    if not sp["train"]:
        def _pred(sample):
            # Untrained fallback. Shape comes from the input mask, not from the
            # label: a prediction function must never touch a GT array.
            Y, X = np.asarray(sample["fluid"]).shape[-2:]
            z = np.zeros((Y, X), dtype=np.float32)
            return z, z.copy()
        summary = evaluate_on_split(ds, sp["test"], _pred)
        summary.update({"baseline": "fno_aware", "wind_aware": True,
                          "is_reference": False, "note": "no training samples"})
        save_summary(Path(out_dir), summary); return summary

    inputs, targets_band, shadows = [], [], []
    for i in sp["train"]:
        s = ds[i]
        inputs.append(_slab_input(s, _input_image(s, src_z_m)))
        targets_band.append(torch.from_numpy(np.asarray(s["spl_band"], dtype=np.float32)))
        shadows.append(torch.from_numpy(np.asarray(s["shadow_mask"]).astype(np.float32)))
    target_mu = torch.stack(targets_band).mean()
    target_sd = torch.stack(targets_band).std().clamp_min(1.0)
    shadow_weight = float(cfg.get("shadow_loss_weight", 2.0))
    pos_count = sum(int(s.sum().item()) for s in shadows)
    tot = sum(s.numel() for s in shadows)
    pos_rate = max(1e-6, pos_count / max(tot, 1))
    pos_weight = torch.tensor((1.0 - pos_rate) / pos_rate, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    c_in_total = inputs[0].shape[0]
    # n_band SPL channels + 1 shadow logit channel
    model = _FNO2D(c_in=c_in_total, c_out=n_band + 1, modes=modes).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    n = len(inputs)
    batch_size = int(cfg.get("batch_size", 2))
    for _ in range(epochs):
        perm = torch.randperm(n).tolist()
        for s in range(0, n, batch_size):
            sel = perm[s:s + batch_size]
            xb = torch.stack([inputs[i] for i in sel]).to(device)
            yb = torch.stack([targets_band[i] for i in sel]).to(device)
            sb = torch.stack([shadows[i] for i in sel]).to(device)
            out = model(xb)
            spl_pred = out[:, :n_band] * target_sd + target_mu
            shadow_logit = out[:, n_band]
            mse = (spl_pred - yb).pow(2).mean()
            shadow_loss = bce(shadow_logit, sb)
            loss = mse + shadow_weight * shadow_loss
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()

    def _pred(sample):
        x = _slab_input(sample, _input_image(sample, src_z_m)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x).squeeze(0)
            spl_band = (out[:n_band] * target_sd + target_mu).cpu().numpy()
            # No-wind pass: the model's own still-air field. delta is the
            # difference of the two passes, with no clamping (the previous
            # np.minimum(delta, -1) under the shadow head was threshold gaming).
            out_still = model(_no_wind_input(x)).squeeze(0)
            band_still = (out_still[:n_band] * target_sd + target_mu).cpu().numpy()
        spl_dba = a_weighted_spl(spl_band, axis=0).astype(np.float32)
        spl_still = a_weighted_spl(band_still, axis=0).astype(np.float32)
        delta = (spl_dba - spl_still).astype(np.float32)
        return spl_dba, delta, spl_band.astype(np.float32)

    summary = evaluate_on_split(ds, sp["test"], _pred, include_bands=True)
    summary.update({"baseline": "fno_aware", "wind_aware": True,
                     "is_reference": False, "epochs": epochs, "modes": modes,
                     "wind_delta_from_zeroed_wind_pass": True,
                     "still_air_pass_out_of_distribution": True})
    save_summary(Path(out_dir), summary)
    return summary
