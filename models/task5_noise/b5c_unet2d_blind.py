"""b5c: Wind-blind 2D-UNet on building mask.

Reference: paper Sec 4.5 row 3. 2D-UNet whose input channels are
[slab_solid_frac, dx_norm, dy_norm, log_r] and whose output is the predicted
ground SPL map. No wind input. ``delta`` is identically zero.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.task5_acoustic import DEFAULT_SRC_Z_RR
from models.task5_noise._common import load_task5, evaluate_on_split, save_summary


def _input_image(sample: dict, src_z_m: float) -> torch.Tensor:
    field = np.asarray(sample["field"])
    fluid = np.asarray(sample["fluid"])
    _, Z, Y, X = field.shape
    dx = float(sample["dx"])
    sx, sy = float(sample["src_xy"][0]), float(sample["src_xy"][1])
    x_axis = (np.arange(X) + 0.5) * dx
    y_axis = (np.arange(Y) + 0.5) * dx
    xx, yy = np.meshgrid(x_axis, y_axis)
    dxg = ((xx - sx) / 1000.0).astype(np.float32)
    dyg = ((yy - sy) / 1000.0).astype(np.float32)
    rg = np.sqrt(dxg ** 2 + dyg ** 2 + (src_z_m / 1000.0) ** 2).astype(np.float32)
    log_r = np.log10(np.maximum(rg, 1e-3)).astype(np.float32)
    slab_solid = (1.0 - fluid).mean(axis=0).astype(np.float32)
    return torch.from_numpy(np.stack([slab_solid, dxg, dyg, log_r])).float()


class _DoubleConv(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class _UNet2D(nn.Module):
    def __init__(self, c_in: int = 4, base: int = 16):
        super().__init__()
        self.d1 = _DoubleConv(c_in, base)
        self.d2 = _DoubleConv(base, base * 2)
        self.d3 = _DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = _DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = _DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        # Pad H,W up to a multiple of 4 so two MaxPool(2) + two ConvTranspose(2)
        # round-trip cleanly with concatenable skip-connections.
        H0, W0 = x.shape[-2:]
        pad_h = (-H0) % 4
        pad_w = (-W0) % 4
        if pad_h or pad_w:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h))
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        u2 = self.u2(x3); u2 = self.c2(torch.cat([u2, x2], 1))
        u1 = self.u1(u2); u1 = self.c1(torch.cat([u1, x1], 1))
        out = self.out(u1).squeeze(1)
        return out[..., :H0, :W0]


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    # Re-referenced datum (height above the acoustic ground), same fallback the
    # other seven baselines use. DEFAULT_Z_S_M is the retired 100 m AGL datum.
    src_z_m = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    epochs = int(cfg.get("epochs", 30))
    lr = float(cfg.get("lr", 1e-3))

    if not sp["train"]:
        def _pred(sample):
            # Untrained fallback. Shape comes from the input mask, not from the
            # label: a prediction function must never touch a GT array.
            Y, X = np.asarray(sample["fluid"]).shape[-2:]
            z = np.zeros((Y, X), dtype=np.float32)
            return z, z.copy()
        summary = evaluate_on_split(ds, sp["test"], _pred)
        summary.update({"baseline": "unet2d_blind", "wind_aware": False,
                          "is_reference": False, "note": "no training samples"})
        save_summary(Path(out_dir), summary)
        return summary

    train_x = [_input_image(ds[i], src_z_m) for i in sp["train"]]
    train_y = [torch.from_numpy(np.asarray(ds[i]["spl_dba"], dtype=np.float32))
               for i in sp["train"]]
    target_mu = torch.stack(train_y).mean()
    target_sd = torch.stack(train_y).std().clamp_min(1.0)

    model = _UNet2D().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    n = len(train_x)
    batch_size = int(cfg.get("batch_size", 4))
    for _ in range(epochs):
        perm = torch.randperm(n).tolist()
        for s in range(0, n, batch_size):
            sel = perm[s:s + batch_size]
            xb = torch.stack([train_x[i] for i in sel]).to(device)
            yb = torch.stack([train_y[i] for i in sel]).to(device)
            pred = model(xb) * target_sd + target_mu
            loss = (pred - yb).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()

    def _pred(sample):
        with torch.no_grad():
            inp = _input_image(sample, src_z_m).unsqueeze(0).to(device)
            spl = (model(inp) * target_sd + target_mu).squeeze(0).cpu().numpy()
        return spl.astype(np.float32), np.zeros_like(spl, dtype=np.float32)

    summary = evaluate_on_split(ds, sp["test"], _pred)
    summary.update({"baseline": "unet2d_blind", "wind_aware": False,
                     "is_reference": False, "epochs": epochs})
    save_summary(Path(out_dir), summary)
    return summary
