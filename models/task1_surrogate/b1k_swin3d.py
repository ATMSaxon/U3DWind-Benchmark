"""B1k: 3D Swin-Transformer-like surrogate.

Simplified 3D windowed self-attention with shifted windows.
- Patch embed 4x4x4
- 2 stages (depth 2 each)
- Window size 4x4x4
- Pixel-shuffle upsample back to full resolution.
AMP FP16 by default.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# einops is an optional dependency, handled the way xgboost, sklearn and
# neuralop are: importing this module must not fail, or the registry cannot even
# be listed on a machine that will never run this baseline. The check moves to
# the entry point, where a missing dependency is a runtime error for one
# baseline instead of an import error for the whole task.
try:
    from einops import rearrange
except ImportError:                                    # pragma: no cover - env dependent
    rearrange = None


def _require_einops() -> None:
    if rearrange is None:
        raise RuntimeError("einops not installed; pip install einops "
                           "(needed by the b1k_swin3d baseline only)")

from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, build_input, resolve_in_channels)


def window_partition(x, ws):
    """x: (B, Z, Y, X, C) -> (num_windows*B, ws^3, C)."""
    B, Z, Y, X, C = x.shape
    return rearrange(x, "b (nz wz) (ny wy) (nx wx) c -> (b nz ny nx) (wz wy wx) c",
                     wz=ws, wy=ws, wx=ws)


def window_reverse(win, ws, Z, Y, X):
    """win: (num_windows*B, ws^3, C) -> (B, Z, Y, X, C)."""
    return rearrange(win, "(b nz ny nx) (wz wy wx) c -> b (nz wz) (ny wy) (nx wx) c",
                     nz=Z // ws, ny=Y // ws, nx=X // ws, wz=ws, wy=ws, wx=ws)


class WindowAttn3D(nn.Module):
    def __init__(self, dim, num_heads, ws):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.ws = ws
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(out)


class SwinBlock3D(nn.Module):
    def __init__(self, dim, num_heads, ws, shift=0, mlp_ratio=2.0):
        super().__init__()
        self.ws = ws
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttn3D(dim, num_heads, ws)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        # x: (B, Z, Y, X, C)
        B, Z, Y, X, C = x.shape
        shortcut = x
        xn = self.norm1(x)
        if self.shift:
            xn = torch.roll(xn, shifts=(-self.shift, -self.shift, -self.shift), dims=(1, 2, 3))
        win = window_partition(xn, self.ws)
        win = self.attn(win)
        xn = window_reverse(win, self.ws, Z, Y, X)
        if self.shift:
            xn = torch.roll(xn, shifts=(self.shift, self.shift, self.shift), dims=(1, 2, 3))
        x = shortcut + xn
        x = x + self.mlp(self.norm2(x))
        return x


class Swin3D(nn.Module):
    def __init__(self, in_ch=4, out_ch=4, dim=48, ws=4, heads=(3, 6), depth=(2, 2), patch=4):
        super().__init__()
        self.patch = patch
        self.ws = ws
        self.patch_embed = nn.Conv3d(in_ch, dim, kernel_size=patch, stride=patch)
        self.stage1 = nn.ModuleList([
            SwinBlock3D(dim, heads[0], ws, shift=(i % 2) * (ws // 2)) for i in range(depth[0])
        ])
        self.downsample = nn.Conv3d(dim, dim * 2, kernel_size=2, stride=2)
        self.stage2 = nn.ModuleList([
            SwinBlock3D(dim * 2, heads[1], ws, shift=(i % 2) * (ws // 2)) for i in range(depth[1])
        ])
        self.upsample = nn.ConvTranspose3d(dim * 2, dim, kernel_size=2, stride=2)
        # Project back to patch voxels then pixel-shuffle via conv-transpose
        self.head = nn.ConvTranspose3d(dim, out_ch, kernel_size=patch, stride=patch)

    def _pad_to_ws(self, x, factor):
        # x: (B, C, Z, Y, X); pad to multiples of factor
        B, C, Z, Y, X = x.shape
        pz = (factor - Z % factor) % factor
        py = (factor - Y % factor) % factor
        px = (factor - X % factor) % factor
        if pz or py or px:
            x = F.pad(x, (0, px, 0, py, 0, pz))
        return x, (Z, Y, X)

    def _run_stage(self, x_bc, blocks):
        # x_bc: (B, C, Z, Y, X) -> permute to (B, Z, Y, X, C) for swin blocks
        x = x_bc.permute(0, 2, 3, 4, 1).contiguous()
        for blk in blocks:
            x = blk(x)
        return x.permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, x):
        orig_shape = x.shape[-3:]
        x = self.patch_embed(x)  # (B, dim, Z/p, Y/p, X/p)
        x, _ = self._pad_to_ws(x, self.ws)
        x = self._run_stage(x, self.stage1)
        x, _ = self._pad_to_ws(x, 2 * self.ws)
        x = self.downsample(x)
        x, _ = self._pad_to_ws(x, self.ws)
        x = self._run_stage(x, self.stage2)
        x = self.upsample(x)
        x = self.head(x)
        # center-crop back to original input spatial size
        Z, Y, X = orig_shape
        return x[..., :Z, :Y, :X]


def train_and_evaluate(cfg, split, held_out_city, seed, out_dir, splits=None):
    """Train + evaluate Swin3D.

    ``splits`` overrides the split this run would compute for itself. The
    conformal wrapper (b1k_swin3d_conformal) needs a base model that has never
    seen its calibration cases, and the only way to guarantee that is to hand
    the reduced training pool in rather than to recompute it here.
    """
    _require_einops()
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)

    index_path = Path(cfg["index"])
    ds = LAATDataset(index_path,
                     variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
                     crop_z=tuple(cfg.get("crop_z", (0, 32))),
                     crop_xy=cfg.get("crop_xy"))
    if splits is None:
        splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    train_dl = DataLoader(torch.utils.data.Subset(ds, splits["train"]), batch_size=1, shuffle=True, num_workers=0)
    val_dl = DataLoader(torch.utils.data.Subset(ds, splits["val"]), batch_size=1, shuffle=False, num_workers=0)
    test_dl = DataLoader(torch.utils.data.Subset(ds, splits["test"]), batch_size=1, shuffle=False, num_workers=0)

    grid_shape = tuple(ds[0]["field"].shape[-3:])
    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = Swin3D(in_ch=in_ch, out_ch=4,
                   dim=cfg.get("dim", 48), ws=cfg.get("window_size", 4),
                   heads=tuple(cfg.get("heads", (3, 6))),
                   depth=tuple(cfg.get("depth", (2, 2))),
                   patch=cfg.get("patch", 4)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.get("amp", True))

    best_val = float("inf"); hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr = 0.0; t0 = time.time()
        for batch in train_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=cfg.get("amp", True)):
                pred = model(inp)
                loss = F.l1_loss(pred, tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr += loss.item()
        tr /= max(1, len(train_dl))
        print(f"[swin3d] ep={ep} train_l1={tr:.4f} dt={time.time()-t0:.1f}s", flush=True)

        if (ep + 1) % cfg.get("val_every", 2) == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                if len(val_dl) > 0:
                    vl = 0.0
                    for batch in val_dl:
                        inp, tgt = build_input(batch, grid_shape, device)
                        pred = model(inp)
                        vl += F.l1_loss(pred, tgt).item()
                    vl /= len(val_dl)
                else:
                    vl = tr
            hist.append({"epoch": ep, "train_l1": tr, "val_l1": vl})
            if vl < best_val:
                best_val = vl
                torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False))
    model.eval()
    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                pred = model(inp)
            records.append(evaluate_field(pred[0, :3], tgt[0, :3],
                                          mask=batch["mask"][0],
                                          norm_stats=norm_stats))

    summary = {
        "val_best_l1": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        "n_train": len(splits["train"]),
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
