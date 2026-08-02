"""B5i: FNO-3D conditioned on sparse sensor tokens.

The FNO input stack is (scattered u, v, w, mask, Gaussian-blurred sensor
density). We build this stack directly at the coarse FNO resolution to avoid
a full-res (~1 GB) tensor on GPU at batch_size=1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_task5, train_dl_reconstructor, coarse_scatter


def _sensor_density(mask: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    """Gaussian-blur the sensor mask to produce a smooth density channel.

    ``mask`` is (B, 1, Z, Y, X). Three separable 1D depth-wise convolutions
    with constant (zero) padding; replicate-padding is not supported for 6-D
    pad tuples on 5-D inputs, hence the mode='constant' choice below."""
    B, C, Z, Y, X = mask.shape
    r = int(max(1, round(sigma * 3)))
    k = torch.arange(-r, r + 1, dtype=mask.dtype, device=mask.device)
    g = torch.exp(-(k ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    d = mask
    for axis, ksize in ((2, Z), (3, Y), (4, X)):
        kshape = [1, 1, 1, 1, 1]
        kshape[axis] = 2 * r + 1
        weight = g.view(*kshape)
        pad = [0, 0, 0, 0, 0, 0]
        pad[(4 - axis) * 2] = r
        pad[(4 - axis) * 2 + 1] = r
        d = F.pad(d, pad, mode="constant", value=0.0)
        d = F.conv3d(d, weight)
    return d


class SpectralBlock3d(nn.Module):
    def __init__(self, ch, modes=(8, 8, 4)):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (ch * ch)
        self.weight = nn.Parameter(scale * torch.randn(ch, ch, *modes, dtype=torch.cfloat))
        self.w = nn.Conv3d(ch, ch, 1)

    def forward(self, x):
        B, C, Z, Y, X = x.shape
        mz = min(self.modes[0], Z); my = min(self.modes[1], Y); mx = min(self.modes[2], X // 2 + 1)
        # FFT is numerically unstable under autocast fp16; keep it in fp32.
        x32 = x.float()
        xf = torch.fft.rfftn(x32, dim=(-3, -2, -1))
        out = torch.zeros_like(xf)
        out[:, :, :mz, :my, :mx] = torch.einsum(
            "bizyx,oizyx->bozyx", xf[:, :, :mz, :my, :mx],
            self.weight[:, :, :mz, :my, :mx])
        spec = torch.fft.irfftn(out, s=(Z, Y, X), dim=(-3, -2, -1)).to(x.dtype)
        return self.w(x) + spec


class FNOSensor(nn.Module):
    def __init__(self, in_ch: int = 5, width: int = 32, n_layers: int = 4,
                 modes=(8, 8, 4), coarse_shape=(32, 80, 96)):
        super().__init__()
        self.coarse_shape = tuple(int(v) for v in coarse_shape)
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.blocks = nn.ModuleList([SpectralBlock3d(width, modes) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, width, 1), nn.GELU(),
                                  nn.Conv3d(width, 3, 1))

    def forward_coarse(self, x_c, out_shape=None):
        h = self.lift(x_c)
        for blk in self.blocks:
            h = F.gelu(blk(h))
        y = self.proj(h)
        if out_shape is not None and tuple(out_shape) != tuple(x_c.shape[-3:]):
            y = F.interpolate(y, size=tuple(out_shape), mode="trilinear",
                              align_corners=False)
        return y

    def forward(self, x):
        B, C, Z, Y, X = x.shape
        Cz, Cy, Cx = self.coarse_shape
        Cz = min(Cz, Z); Cy = min(Cy, Y); Cx = min(Cx, X)
        if (Cz, Cy, Cx) != (Z, Y, X):
            x_c = F.interpolate(x, size=(Cz, Cy, Cx), mode="trilinear", align_corners=False)
        else:
            x_c = x
        y_c = self.forward_coarse(x_c)
        if (Cz, Cy, Cx) != (Z, Y, X):
            y = F.interpolate(y_c, size=(Z, Y, X), mode="trilinear", align_corners=False)
        else:
            y = y_c
        return y


def _forward_factory(coarse_shape):
    Cz, Cy, Cx = [int(v) for v in coarse_shape]

    def forward_fn(model, batch, device):
        tgt = batch["field"].to(device).float()
        fluid = batch["fluid"].to(device).float()
        B, _, Z, Y, X = tgt.shape
        cz = min(Cz, Z); cy = min(Cy, Y); cx = min(Cx, X)
        scatters, masks = [], []
        for b in range(B):
            sample = {"field": batch["field"][b], "fluid": batch["fluid"][b],
                      "sensor_grid_idx": batch["sensor_grid_idx"][b],
                      "sensor_vals": batch["sensor_vals"][b]}
            sc, mk = coarse_scatter(sample, (cz, cy, cx))
            scatters.append(sc); masks.append(mk)
        sc = torch.stack(scatters, dim=0).to(device)              # (B, 3, cz, cy, cx)
        mk = torch.stack(masks, dim=0).to(device)                 # (B, 1, cz, cy, cx)
        density = _sensor_density(mk)
        inp = torch.cat([sc, mk, density], dim=1)                 # (B, 5, cz, cy, cx)
        pred = model.forward_coarse(inp, out_shape=(Z, Y, X))
        return pred, tgt, fluid
    return forward_fn


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    coarse_shape = tuple(cfg.get("coarse_shape", (32, 80, 96)))
    model = FNOSensor(in_ch=5, width=int(cfg.get("width", 32)),
                      n_layers=int(cfg.get("n_layers", 4)),
                      modes=tuple(cfg.get("modes", (8, 8, 4))),
                      coarse_shape=coarse_shape).to(device)
    forward_fn = _forward_factory(coarse_shape)
    # Disable AMP: torch's GradScaler does not support complex-float FNO
    # spectral weights (``torch._amp_foreach_non_finite_check_and_unscale_``
    # is not implemented for ComplexFloat), so we run fno_sensor in fp32.
    cfg = {**cfg, "amp": False}
    return train_dl_reconstructor(model, ds, splits, cfg, device, out_dir,
                                  forward_fn=forward_fn, baseline_name="fno_sensor")
