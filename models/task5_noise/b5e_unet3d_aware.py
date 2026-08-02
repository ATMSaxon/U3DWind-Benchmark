"""b5e: Wind-aware 3D-UNet.

Reference: paper Sec 4.5 row 5. Volumetric wind tensor (3, Z, Y, X) plus
fluid mask is fed to a 3D conv encoder; the encoder pools along Z to produce
a 2D feature map that is concatenated with geometry features and decoded to
the ground SPL via a 2D-UNet head.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.task5_acoustic import DEFAULT_LW_DBA, DEFAULT_SRC_Z_RR
from models.task5_noise._common import (
    load_task5, evaluate_on_split, save_summary,
)
from models.task5_noise.b5c_unet2d_blind import _UNet2D, _input_image


class _Conv3D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class _WindEncoder3D(nn.Module):
    def __init__(self, c_in: int = 4, base: int = 8):
        super().__init__()
        self.b1 = _Conv3D(c_in, base)
        self.b2 = _Conv3D(base, base * 2)
    def forward(self, x):  # (B, 4, Z, Y, X)
        x = self.b1(x); x = self.b2(x)
        return x.mean(dim=2)  # collapse Z


class _UNet3DAware(nn.Module):
    """Wind-aware 3D-UNet with two output heads:

    - SPL head: regresses the wind-aware ground SPL field (single channel).
    - Shadow head: predicts a per-cell shadow logit (single channel) trained
      against the ground-truth building-diffraction shadow mask via BCE. The
      auxiliary shadow loss is what teaches the volumetric encoder to keep the
      discrete shadow boundary that pure SPL regression smooths away. It is a
      training signal only: the reported prediction is the SPL head, so the
      shadow logit can no longer be used to force the delta past a metric
      threshold.
    """
    def __init__(self, c_geom: int = 4, c_wind: int = 4):
        super().__init__()
        self.wind_enc = _WindEncoder3D(c_in=c_wind, base=8)
        self.spl_head = _UNet2D(c_in=c_geom + 16, base=16)
        self.shadow_head = _UNet2D(c_in=c_geom + 16, base=16)
    def forward(self, geom, wind):
        wf = self.wind_enc(wind)
        feat = torch.cat([geom, wf], dim=1)
        return self.spl_head(feat), self.shadow_head(feat)


def _wind_input(sample: dict) -> torch.Tensor:
    field = np.asarray(sample["field"], dtype=np.float32)
    fluid = np.asarray(sample["fluid"], dtype=np.float32)[None]
    return torch.from_numpy(np.concatenate([field, fluid], axis=0))


def _no_wind_input(wind: torch.Tensor) -> torch.Tensor:
    """Same tensor with the three velocity channels zeroed, mask kept.

    Feeding this through the trained network gives the model's *own* still-air
    prediction, which is what the wind delta must be measured against. The
    earlier code subtracted an analytic free field with no building term, so a
    -24 dB diffraction field was being scored as if it were the +/- 1 dB wind
    field.

    Caveat that travels into the summary as ``still_air_pass_out_of_
    distribution``: an all-zero velocity volume never appears in training (every
    corpus case has a wind field), so this pass is an extrapolation. The wind
    column is therefore the model's own attribution of the wind, not an
    interpolation the training distribution supports.
    """
    out = wind.clone()
    out[:, :3] = 0.0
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

    if not sp["train"]:
        def _pred(sample):
            # Untrained fallback. Shape comes from the input mask, not from the
            # label: a prediction function must never touch a GT array.
            Y, X = np.asarray(sample["fluid"]).shape[-2:]
            z = np.zeros((Y, X), dtype=np.float32)
            return z, z.copy()
        summary = evaluate_on_split(ds, sp["test"], _pred)
        summary.update({"baseline": "unet3d_aware", "wind_aware": True,
                          "is_reference": False, "note": "no training samples"})
        save_summary(Path(out_dir), summary); return summary

    train_idx = list(sp["train"])
    # Preload only the small 2D tensors. The full (4, Z, Y, X) wind volume is
    # ~405 MB per sample, so materialising all ~190 of them at once would need
    # ~78 GB of RAM. Build the wind mini-batch lazily from the already-resident
    # payloads inside the step loop instead, so peak RAM stays bounded by
    # batch_size rather than by the size of the train split.
    geom = [_input_image(ds[i], src_z_m) for i in sp["train"]]
    targs = [torch.from_numpy(np.asarray(ds[i]["spl_dba"], dtype=np.float32))
             for i in sp["train"]]
    shadows = [torch.from_numpy(np.asarray(ds[i]["shadow_mask"]).astype(np.float32))
               for i in sp["train"]]
    # Keep training tensors on CPU; move mini-batches to GPU per step.
    target_mu = torch.stack(targs).mean()
    target_sd = torch.stack(targs).std().clamp_min(1.0)
    shadow_weight = float(cfg.get("shadow_loss_weight", 2.0))
    # Class imbalance correction: shadow voxels are typically <10 percent of
    # the grid, so plain BCE collapses to predicting no-shadow. Use the
    # empirical positive rate to set pos_weight = (1 - p) / p.
    pos_count = sum(int(s.sum().item()) for s in shadows)
    tot = sum(s.numel() for s in shadows)
    pos_rate = max(1e-6, pos_count / max(tot, 1))
    pos_weight = torch.tensor((1.0 - pos_rate) / pos_rate, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = _UNet3DAware().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    n = len(geom)
    batch_size = int(cfg.get("batch_size", 1))
    for _ in range(epochs):
        perm = torch.randperm(n).tolist()
        for s in range(0, n, batch_size):
            sel = perm[s:s + batch_size]
            gb = torch.stack([geom[i] for i in sel]).to(device)
            wb = torch.stack([_wind_input(ds[train_idx[i]]) for i in sel]).to(device)
            yb = torch.stack([targs[i] for i in sel]).to(device)
            sb = torch.stack([shadows[i] for i in sel]).to(device)
            spl_logit, shadow_logit = model(gb, wb)
            pred = spl_logit * target_sd + target_mu
            mse = (pred - yb).pow(2).mean()
            shadow = bce(shadow_logit, sb)
            loss = mse + shadow_weight * shadow
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()

    def _pred(sample):
        g = _input_image(sample, src_z_m).unsqueeze(0).to(device)
        w = _wind_input(sample).unsqueeze(0).to(device)
        with torch.no_grad():
            spl_logit, _ = model(g, w)
            spl = (spl_logit * target_sd + target_mu).squeeze(0).cpu().numpy()
            # Second forward pass with the wind zeroed: the model's own still-air
            # prediction. delta = wind pass - no-wind pass isolates what the
            # network attributes to the wind, on the same footing as the
            # reference's (spl_dba - spl_still). No clamping: the previous
            # np.minimum(delta, -1) wherever the shadow head fired existed only
            # to cross the IoU threshold and it corrupted the direction score.
            spl_still_logit, _ = model(g, _no_wind_input(w))
            spl_still = (spl_still_logit * target_sd
                          + target_mu).squeeze(0).cpu().numpy()
        delta = (spl - spl_still).astype(np.float32)
        return spl.astype(np.float32), delta

    summary = evaluate_on_split(ds, sp["test"], _pred)
    summary.update({"baseline": "unet3d_aware", "wind_aware": True,
                     "is_reference": False, "epochs": epochs,
                     # The wind column comes from a second forward pass with the
                     # velocity channels zeroed, an input the network never saw
                     # in training. Honest, but an extrapolation.
                     "wind_delta_from_zeroed_wind_pass": True,
                     "still_air_pass_out_of_distribution": True})
    save_summary(Path(out_dir), summary)
    return summary
