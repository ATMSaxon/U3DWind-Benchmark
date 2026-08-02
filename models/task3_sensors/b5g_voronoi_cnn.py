"""B5g: Voronoi CNN (Fukami, Fukagata, Taira 2021).

Inputs are a Voronoi partition of sensor values plus a binary sensor-location
mask channel. A small 3D CNN refines the piecewise-constant Voronoi input into
a dense velocity field.

Memory note: we build the Voronoi partition directly at the coarse resolution
instead of scattering at full-res and downsampling. This is both faster (a
single kD-tree query over ~250k points rather than 25M) and avoids the
~380 MB full-res tensor on GPU that used to OOM the DL pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ._common import load_task5, query_axes, train_dl_reconstructor


def _voronoi_coarse(sample: dict, coarse_shape) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a Voronoi partition directly on the coarse grid.

    Returns
    -------
    vor  : (3, Cz, Cy, Cx) float32 - Voronoi values per coarse voxel.
    mask : (1, Cz, Cy, Cx) float32 - 1 at coarse voxels that contain at
           least one sensor, else 0.
    """
    Z, Y, X = sample["field"].shape[-3:]
    pos = sample["sensor_pos"].numpy()
    vals = sample["sensor_vals"].numpy()
    Cz = min(int(coarse_shape[0]), Z)
    Cy = min(int(coarse_shape[1]), Y)
    Cx = min(int(coarse_shape[2]), X)
    # Coarse grid spans the real lattice extent, so the nearest-sensor lookup
    # is done in the same frame the sensor positions live in.
    az, ay, ax = query_axes(sample)
    zs = np.linspace(float(az[0]), float(az[-1]), Cz)
    ys = np.linspace(float(ay[0]), float(ay[-1]), Cy)
    xs = np.linspace(float(ax[0]), float(ax[-1]), Cx)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    q = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)
    _, idx = cKDTree(pos).query(q, k=1)
    vor = vals[idx].reshape(Cz, Cy, Cx, 3).transpose(3, 0, 1, 2).astype(np.float32)
    vor_t = torch.from_numpy(vor)
    # coarse sensor-presence mask
    sidx = sample["sensor_grid_idx"]
    iz = (sidx[:, 0].float() * (Cz / max(Z, 1))).long().clamp_max(Cz - 1)
    iy = (sidx[:, 1].float() * (Cy / max(Y, 1))).long().clamp_max(Cy - 1)
    ix = (sidx[:, 2].float() * (Cx / max(X, 1))).long().clamp_max(Cx - 1)
    mk = torch.zeros((1, Cz, Cy, Cx), dtype=torch.float32)
    mk[0, iz, iy, ix] = 1.0
    return vor_t, mk


class VoronoiCNN(nn.Module):
    """3D CNN that refines a Voronoi scatter. Operates at a coarse resolution
    and tri-linearly upsamples back to the ground-truth grid to keep memory
    bounded on large LAAT volumes (~32x831x954)."""

    def __init__(self, in_ch: int = 4, base: int = 32, coarse_shape=(32, 80, 96)):
        super().__init__()
        self.coarse_shape = tuple(int(v) for v in coarse_shape)
        def blk(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, co), co), nn.SiLU(inplace=True),
                nn.Conv3d(co, co, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, co), co), nn.SiLU(inplace=True),
            )
        self.net = nn.Sequential(
            blk(in_ch, base), blk(base, base * 2), blk(base * 2, base * 2),
            blk(base * 2, base), nn.Conv3d(base, 3, 1),
        )

    def forward_coarse(self, x_c, out_shape=None):
        y_c = self.net(x_c)
        if out_shape is not None and tuple(out_shape) != tuple(x_c.shape[-3:]):
            y_c = F.interpolate(y_c, size=tuple(out_shape),
                                mode="trilinear", align_corners=False)
        return y_c

    def forward(self, x):
        # Backward-compat path accepts full-res inputs.
        B, C, Z, Y, X = x.shape
        Cz, Cy, Cx = self.coarse_shape
        Cz = min(Cz, Z); Cy = min(Cy, Y); Cx = min(Cx, X)
        if (Cz, Cy, Cx) != (Z, Y, X):
            x_c = F.interpolate(x, size=(Cz, Cy, Cx), mode="trilinear", align_corners=False)
        else:
            x_c = x
        y_c = self.net(x_c)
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
        vors, masks = [], []
        for b in range(B):
            sample = {"field": batch["field"][b], "fluid": batch["fluid"][b],
                      "sensor_pos": batch["sensor_pos"][b],
                      "sensor_vals": batch["sensor_vals"][b],
                      "sensor_grid_idx": batch["sensor_grid_idx"][b],
                      "dx": (batch["dx"][b] if torch.is_tensor(batch["dx"]) else batch["dx"][b]),
                      "dz": (batch["dz"][b] if torch.is_tensor(batch["dz"]) else batch["dz"][b])}
            for key in ("z_coords", "y_coords", "x_coords"):
                if key in batch:
                    sample[key] = batch[key][b]
            vor, mk = _voronoi_coarse(sample, (cz, cy, cx))
            vors.append(vor); masks.append(mk)
        vor = torch.stack(vors, dim=0).to(device)                 # (B, 3, cz, cy, cx)
        mk = torch.stack(masks, dim=0).to(device)                 # (B, 1, cz, cy, cx)
        inp = torch.cat([vor, mk], dim=1)                         # (B, 4, cz, cy, cx)
        pred = model.forward_coarse(inp, out_shape=(Z, Y, X))
        return pred, tgt, fluid
    return forward_fn


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    coarse_shape = tuple(cfg.get("coarse_shape", (32, 80, 96)))
    model = VoronoiCNN(in_ch=4, base=int(cfg.get("base", 32)),
                       coarse_shape=coarse_shape).to(device)
    forward_fn = _forward_factory(coarse_shape)
    return train_dl_reconstructor(model, ds, splits, cfg, device, out_dir,
                                  forward_fn=forward_fn, baseline_name="voronoi_cnn")
