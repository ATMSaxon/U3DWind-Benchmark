"""B5j: Query-grid cross-attention transformer.

Sensor nodes are tokens (pos + value). A coarse query grid cross-attends to
sensor tokens with Fourier-feature positional encodings. We predict the
velocity at every coarse query voxel and trilinearly upsample to the LAAT
grid. Keeps attention over a small (<= 4096) query set.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_task5, normalised_positions, train_dl_reconstructor


def _fourier_enc(x: torch.Tensor, n_freq: int = 6) -> torch.Tensor:
    freqs = 2.0 ** torch.arange(n_freq, device=x.device, dtype=x.dtype)
    y = x.unsqueeze(-1) * freqs * np.pi
    return torch.cat([y.sin().flatten(-2), y.cos().flatten(-2)], dim=-1)


class CrossAttnBlock(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, q, kv):
        a, _ = self.attn(self.ln1(q), kv, kv)
        q = q + a
        q = q + self.mlp(self.ln2(q))
        return q


class SensorTransformer(nn.Module):
    def __init__(self, d: int = 128, heads: int = 4, n_blocks: int = 3,
                 n_freq: int = 6):
        super().__init__()
        enc_dim = 3 * 2 * n_freq
        self.n_freq = n_freq
        self.sensor_embed = nn.Linear(enc_dim + 3, d)
        self.query_embed = nn.Linear(enc_dim, d)
        self.blocks = nn.ModuleList([CrossAttnBlock(d, heads) for _ in range(n_blocks)])
        self.head = nn.Linear(d, 3)

    def forward(self, q_pos, s_pos, s_val):
        # q_pos: (B, Nq, 3) normalized; s_pos: (B, Ns, 3) normalized; s_val: (B, Ns, 3).
        q = self.query_embed(_fourier_enc(q_pos, self.n_freq))
        se = _fourier_enc(s_pos, self.n_freq)
        s = self.sensor_embed(torch.cat([se, s_val], dim=-1))
        for blk in self.blocks:
            q = blk(q, s)
        return self.head(q)   # (B, Nq, 3)


def _forward_factory(coarse_shape):
    Cz, Cy, Cx = coarse_shape

    def forward_fn(model, batch, device):
        tgt = batch["field"].to(device).float()                # (B, 3, Z, Y, X)
        fluid = batch["fluid"].to(device).float()
        B, _, Z, Y, X = tgt.shape

        # coarse query grid (same for all B, normalized to [0, 1])
        qz = torch.linspace(0, 1, Cz, device=device)
        qy = torch.linspace(0, 1, Cy, device=device)
        qx = torch.linspace(0, 1, Cx, device=device)
        gz, gy, gx = torch.meshgrid(qz, qy, qx, indexing="ij")
        q = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).unsqueeze(0).expand(B, -1, -1)

        # Normalise against the real coordinate extent: dividing by (Z-1)*dz
        # put sensors above 1 in z once the lattice offset was carried into
        # the positions, so the query grid and the sensors no longer shared
        # a frame.
        s_pos = normalised_positions(batch["sensor_pos"].to(device).float(), batch)
        s_val = batch["sensor_vals"].to(device).float()
        out = model(q, s_pos, s_val)                             # (B, Nq, 3)
        coarse = out.transpose(1, 2).reshape(B, 3, Cz, Cy, Cx)
        pred = F.interpolate(coarse, size=(Z, Y, X), mode="trilinear", align_corners=True)
        return pred, tgt, fluid
    return forward_fn


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    coarse_shape = tuple(cfg.get("coarse_shape", (8, 16, 16)))
    model = SensorTransformer(d=int(cfg.get("d", 128)),
                              heads=int(cfg.get("heads", 4)),
                              n_blocks=int(cfg.get("n_blocks", 3)),
                              n_freq=int(cfg.get("n_freq", 6))).to(device)
    forward_fn = _forward_factory(coarse_shape)
    return train_dl_reconstructor(model, ds, splits, cfg, device, out_dir,
                                  forward_fn=forward_fn,
                                  baseline_name="sensor_transformer")
