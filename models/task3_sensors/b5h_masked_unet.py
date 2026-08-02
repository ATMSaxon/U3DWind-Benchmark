"""B5h: 3D UNet over a masked sparse input.

Input: 4 channels = (u_scatter, v_scatter, w_scatter, sensor_mask). Sensor
values are placed at their grid-nearest voxels; zeros elsewhere. The network
learns to inpaint the field. Mirrors the Task 1 UNet3D architecture in
reduced form.

Memory note: on the full LAAT grid (32, 831, 954) a (B=1, C=4) fp32 input
is ~480 MB on GPU and blows up the autograd graph when paired with the
upsampled output. We instead build the sensor scatter directly on the coarse
grid via ``coarse_scatter`` and only upsample the prediction at the very end.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_task5, train_dl_reconstructor, coarse_scatter


def _conv_block(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, co), co), nn.SiLU(inplace=True),
        nn.Conv3d(co, co, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, co), co), nn.SiLU(inplace=True),
    )


class MaskedUNet3D(nn.Module):
    """3D UNet that runs at a coarse resolution and tri-linearly upsamples
    the output back to the input spatial shape. Accepts either a full-res or
    already-coarse input tensor; the ``forward_coarse`` path skips the initial
    downsample to avoid an unnecessary full-res tensor in the autograd graph."""

    def __init__(self, in_ch: int = 4, out_ch: int = 3, base: int = 16, depth: int = 3,
                 coarse_shape=(32, 80, 96)):
        super().__init__()
        self.depth = depth
        self.coarse_shape = tuple(int(v) for v in coarse_shape)
        chans = [base * (2 ** i) for i in range(depth + 1)]
        self.inc = _conv_block(in_ch, chans[0])
        self.downs = nn.ModuleList([_conv_block(chans[i], chans[i + 1])
                                    for i in range(depth)])
        self.pool = nn.MaxPool3d(2)
        self.ups = nn.ModuleList([
            nn.ConvTranspose3d(chans[i + 1], chans[i], 2, 2)
            for i in range(depth - 1, -1, -1)
        ])
        self.up_blocks = nn.ModuleList([
            _conv_block(chans[i + 1], chans[i]) for i in range(depth - 1, -1, -1)
        ])
        self.outc = nn.Conv3d(chans[0], out_ch, 1)

    def _pad_to_multiple(self, shape):
        """Round each of (Cz, Cy, Cx) up to the nearest multiple of 2**depth."""
        m = 2 ** self.depth
        return tuple(max(m, ((v + m - 1) // m) * m) for v in shape)

    def _run_unet(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(self.pool(skips[-1])))
        h = skips[-1]
        for k in range(self.depth):
            up = self.ups[k](h)
            skip = skips[self.depth - 1 - k]
            if up.shape[-3:] != skip.shape[-3:]:
                dz = skip.shape[-3] - up.shape[-3]
                dy = skip.shape[-2] - up.shape[-2]
                dx = skip.shape[-1] - up.shape[-1]
                up = F.pad(up, (0, dx, 0, dy, 0, dz))
            h = self.up_blocks[k](torch.cat([skip, up], dim=1))
        return self.outc(h)

    def forward_coarse(self, x_c, out_shape=None):
        """Run UNet on an already-coarse input. ``out_shape`` is the final
        (Z, Y, X) to upsample to; if None, we return the raw coarse output."""
        C_in = x_c.shape[-3:]
        padded = self._pad_to_multiple(C_in)
        if padded != C_in:
            x_c = F.interpolate(x_c, size=padded, mode="trilinear", align_corners=False)
        y_c = self._run_unet(x_c)
        if padded != C_in:
            y_c = F.interpolate(y_c, size=C_in, mode="trilinear", align_corners=False)
        if out_shape is not None and tuple(out_shape) != tuple(C_in):
            y_c = F.interpolate(y_c, size=tuple(out_shape), mode="trilinear",
                                align_corners=False)
        return y_c

    def forward(self, x):
        # Backward-compat path: downsample full-res input on GPU, run, upsample.
        B, C, Z, Y, X = x.shape
        Cz, Cy, Cx = self.coarse_shape
        Cz = min(Cz, Z); Cy = min(Cy, Y); Cx = min(Cx, X)
        padded = self._pad_to_multiple((Cz, Cy, Cx))
        if padded != (Z, Y, X):
            x_c = F.interpolate(x, size=padded, mode="trilinear", align_corners=False)
        else:
            x_c = x
        y_c = self._run_unet(x_c)
        if padded != (Z, Y, X):
            y = F.interpolate(y_c, size=(Z, Y, X), mode="trilinear", align_corners=False)
        else:
            y = y_c
        return y


def _forward_factory(coarse_shape):
    Cz, Cy, Cx = [int(v) for v in coarse_shape]

    def forward_fn(model, batch, device):
        tgt = batch["field"].to(device).float()                 # (B, 3, Z, Y, X)
        fluid = batch["fluid"].to(device).float()               # (B, Z, Y, X)
        B, _, Z, Y, X = tgt.shape
        cz = min(Cz, Z); cy = min(Cy, Y); cx = min(Cx, X)
        scatters, masks = [], []
        for b in range(B):
            sample = {"field": batch["field"][b], "fluid": batch["fluid"][b],
                      "sensor_grid_idx": batch["sensor_grid_idx"][b],
                      "sensor_vals": batch["sensor_vals"][b]}
            sc, mk = coarse_scatter(sample, (cz, cy, cx))
            scatters.append(sc); masks.append(mk)
        sc = torch.stack(scatters, dim=0).to(device)            # (B, 3, cz, cy, cx)
        mk = torch.stack(masks, dim=0).to(device)               # (B, 1, cz, cy, cx)
        inp = torch.cat([sc, mk], dim=1)                        # (B, 4, cz, cy, cx)
        pred = model.forward_coarse(inp, out_shape=(Z, Y, X))   # (B, 3, Z, Y, X)
        return pred, tgt, fluid
    return forward_fn


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    coarse_shape = tuple(cfg.get("coarse_shape", (32, 80, 96)))
    model = MaskedUNet3D(in_ch=4, out_ch=3,
                         base=int(cfg.get("base", 16)),
                         depth=int(cfg.get("depth", 3)),
                         coarse_shape=coarse_shape).to(device)
    forward_fn = _forward_factory(coarse_shape)
    return train_dl_reconstructor(model, ds, splits, cfg, device, out_dir,
                                  forward_fn=forward_fn, baseline_name="masked_unet")
