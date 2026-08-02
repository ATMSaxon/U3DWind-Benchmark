"""B1i: DeepONet for the wind-field surrogate task.

Branch net: MLP over inflow condition (speed, sin_dir, cos_dir, scenario 3-hot).
Trunk net:  MLP over query coords (x, y, z) plus mask value at the query point.
Output:     4 channels (u, v, w, tke) via branch-trunk tensor product summed
            into K latent features, projected to 4 outputs.

Uses FP32 (AMP disabled) because the MLPs are cheap and AMP offers no win.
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

from models.task1_surrogate.b1e_unet3d import SCENARIO_CHANNELS, resolve_in_channels

# DeepONet conditions through the branch vector rather than through input
# planes, so the seasonal one-hot is appended there. The count is exported so
# the config can pin it exactly as the grid baselines pin in_channels.
BRANCH_DIM = 3 + SCENARIO_CHANNELS


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, depth, out_dim):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    def __init__(self, latent: int = 128, hidden: int = 128, depth: int = 4, out_ch: int = 4,
                 branch_dim: int = BRANCH_DIM):
        super().__init__()
        self.latent = latent
        self.out_ch = out_ch
        self.branch_dim = branch_dim
        # Branch over (speed, sin, cos, scenario one-hot) -> latent * out_ch
        self.branch = MLP(branch_dim, hidden, depth, latent * out_ch)
        # Trunk over (x, y, z, mask) -> latent
        self.trunk = MLP(4, hidden, depth, latent)
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, cond: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """cond: (B, branch_dim); coords: (B, N, 4).
        Returns (B, N, out_ch)."""
        B, N, _ = coords.shape
        br = self.branch(cond).view(B, self.out_ch, self.latent)   # (B, C, K)
        tr = self.trunk(coords)                                    # (B, N, K)
        out = torch.einsum("bnk,bck->bnc", tr, br) + self.bias
        return out


def _make_coord_grid(grid_shape, device):
    Z, Y, X = grid_shape
    zz = torch.linspace(0.0, 1.0, Z, device=device)
    yy = torch.linspace(0.0, 1.0, Y, device=device)
    xx = torch.linspace(0.0, 1.0, X, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # (N, 3)


def _build_case(batch, grid_shape, device, n_query: int = 0, rng: torch.Generator = None):
    """Return cond (B, BRANCH_DIM), coords (B, N, 4), target (B, N, 4)."""
    mask = batch["mask"].to(device).float()          # (B, Z, Y, X)
    field = batch["field"].to(device)                # (B, 4, Z, Y, X)
    B = mask.shape[0]
    speed = batch["inflow_speed"].to(device).float().view(B, 1)
    direction = batch["inflow_direction"].to(device).float()
    # The seasonal one-hot rides in the branch vector: without it the three
    # scenarios of one angle are one input with three different targets.
    onehot = batch.get("scenario_onehot")
    if onehot is None:
        raise KeyError("batch has no 'scenario_onehot'; see data/laat_dataset.py")
    onehot = torch.as_tensor(onehot).to(device).float().view(B, SCENARIO_CHANNELS)
    cond = torch.cat([speed,
                      torch.sin(direction * math.pi / 180.0).view(B, 1),
                      torch.cos(direction * math.pi / 180.0).view(B, 1),
                      onehot], dim=1)  # (B, BRANCH_DIM)
    coord_full = _make_coord_grid(grid_shape, device)  # (N, 3)
    mask_flat = mask.view(B, -1, 1)                    # (B, N, 1)
    field_flat = field.view(B, 4, -1).permute(0, 2, 1)  # (B, N, 4)
    N = coord_full.shape[0]
    if n_query and n_query < N:
        idx = torch.randint(0, N, (n_query,), generator=rng, device=device)
        coord_full = coord_full[idx]
        mask_flat = mask_flat[:, idx]
        field_flat = field_flat[:, idx]
    coords = torch.cat([coord_full.unsqueeze(0).expand(B, -1, -1), mask_flat], dim=-1)
    return cond, coords, field_flat


def train_and_evaluate(cfg, split, held_out_city, seed, out_dir):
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
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    train_dl = DataLoader(torch.utils.data.Subset(ds, splits["train"]), batch_size=1, shuffle=True, num_workers=0)
    val_dl = DataLoader(torch.utils.data.Subset(ds, splits["val"]), batch_size=1, shuffle=False, num_workers=0)
    test_dl = DataLoader(torch.utils.data.Subset(ds, splits["test"]), batch_size=1, shuffle=False, num_workers=0)

    grid_shape = tuple(ds[0]["field"].shape[-3:])
    n_query = int(cfg.get("n_query_per_case", 16384))

    branch_dim = resolve_in_channels(cfg, BRANCH_DIM, key="branch_dim")
    model = DeepONet(latent=cfg.get("latent", 128),
                     hidden=cfg.get("hidden", 128),
                     depth=cfg.get("depth", 4),
                     out_ch=4, branch_dim=branch_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))

    rng = torch.Generator(device=device).manual_seed(seed)
    best_val = float("inf")
    hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr = 0.0; t0 = time.time()
        for batch in train_dl:
            cond, coords, tgt = _build_case(batch, grid_shape, device, n_query=n_query, rng=rng)
            opt.zero_grad(set_to_none=True)
            pred = model(cond, coords)
            loss = F.l1_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += loss.item()
        tr /= max(1, len(train_dl))
        print(f"[don] ep={ep} train_l1={tr:.4f} dt={time.time()-t0:.1f}s", flush=True)

        if (ep + 1) % cfg.get("val_every", 2) == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                if len(val_dl) > 0:
                    vl = 0.0
                    for batch in val_dl:
                        cond, coords, tgt = _build_case(batch, grid_shape, device, n_query=0)
                        pred = model(cond, coords)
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
    Z, Y, X = grid_shape
    with torch.no_grad():
        for batch in test_dl:
            cond, coords, tgt = _build_case(batch, grid_shape, device, n_query=0)
            with timed_forward(timings, device):
                pred = model(cond, coords)
            pred_vol = pred.permute(0, 2, 1).reshape(-1, 4, Z, Y, X)[0]
            tgt_vol = tgt.permute(0, 2, 1).reshape(-1, 4, Z, Y, X)[0]
            records.append(evaluate_field(pred_vol[:3], tgt_vol[:3],
                                          mask=batch["mask"][0],
                                          norm_stats=norm_stats))

    summary = {
        "val_best_l1": best_val,
        "conditioning": {"branch_dim": branch_dim, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
