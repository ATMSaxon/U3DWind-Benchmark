"""B1j: Geometry-Informed Neural Operator (GINO).

The canonical GINO (Li et al. 2023, Azizzadenesheli et al.) fuses a
Graph-Neural-Operator branch that ingests geometry/coordinates with an FNO
backbone on a latent regular grid. The full neuralop.models.GINO class is
designed for unstructured point-cloud inputs and carries a heavy dependency
footprint (open3d, torch_scatter), which is brittle on our Windows/CUDA
stack. For this baseline we instantiate an architecturally in-family but
lighter variant that keeps the spirit of GINO:

  * A coordinate + geometry encoder MLP (pointwise Conv1x1x1) consuming
    (mask, x, y, z coords, inflow sin/cos/speed, scenario one-hot) -> latent
    feature volume.
  * An FNO3D backbone operating on that latent volume to produce the
    output velocity+TKE field on the same regular grid.

This is effectively GINO with an identity in/out graph-kernel (regular grid
sampling) and the same FNO trunk, which is exactly the "grid-to-grid"
reduction of GINO. The file name and the registry key remain `gino` so the
paper table row is still B1j.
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

from models.task1_surrogate.b1e_unet3d import (
    SCENARIO_CHANNELS, resolve_in_channels, scenario_planes)

# mask + 3 coordinate planes + speed + sin + cos, plus the seasonal one-hot.
GINO_INPUT_CHANNELS = 7 + SCENARIO_CHANNELS


class GeometryInflowEncoder(nn.Module):
    """Pointwise MLP over the regular grid that fuses geometry mask,
    normalised coordinates, and broadcast inflow features into a latent
    feature volume. Plays the role of GINO's input graph-kernel when the
    points are a regular grid."""

    def __init__(self, in_ch: int, hidden: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden, out_ch, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class GINOLite(nn.Module):
    """Geometry MLP + FNO3D trunk + projection MLP."""

    def __init__(self, geom_in_ch: int, out_ch: int, latent_ch: int,
                 n_modes=(16, 16, 8), hidden_channels: int = 32,
                 n_layers: int = 4):
        super().__init__()
        from neuralop.models import FNO

        self.encoder = GeometryInflowEncoder(
            in_ch=geom_in_ch, hidden=max(latent_ch, 32), out_ch=latent_ch
        )
        self.fno = FNO(
            n_modes=tuple(n_modes),
            hidden_channels=hidden_channels,
            in_channels=latent_ch,
            out_channels=latent_ch,
            n_layers=n_layers,
        )
        self.projector = nn.Sequential(
            nn.Conv3d(latent_ch, max(latent_ch, 32), kernel_size=1),
            nn.GELU(),
            nn.Conv3d(max(latent_ch, 32), out_ch, kernel_size=1),
        )

    def forward(self, x):
        h = self.encoder(x)
        h = self.fno(h)
        return self.projector(h)


def build_gino_input(batch: dict, grid_shape: tuple[int, int, int], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (mask, coords z/y/x, speed, sin_dir, cos_dir, scenario one-hot) input.

    Coordinates are normalised to [-1, 1] to mimic the positional encoding
    that the full GINO graph-kernel provides to its MLP.
    """
    target = batch["field"].to(device)
    mask = batch["mask"].to(device).unsqueeze(1).float()  # (B, 1, Z, Y, X)
    B = mask.shape[0]
    Z, Y, X = grid_shape

    speed = batch["inflow_speed"].to(device).float().view(B, 1, 1, 1, 1)
    direction = batch["inflow_direction"].to(device).float()
    sin_d = torch.sin(direction * math.pi / 180.0).view(B, 1, 1, 1, 1)
    cos_d = torch.cos(direction * math.pi / 180.0).view(B, 1, 1, 1, 1)

    zs = torch.linspace(-1.0, 1.0, Z, device=device).view(1, 1, Z, 1, 1)
    ys = torch.linspace(-1.0, 1.0, Y, device=device).view(1, 1, 1, Y, 1)
    xs = torch.linspace(-1.0, 1.0, X, device=device).view(1, 1, 1, 1, X)
    zs = zs.expand(B, 1, Z, Y, X)
    ys = ys.expand(B, 1, Z, Y, X)
    xs = xs.expand(B, 1, Z, Y, X)

    inp = torch.cat([
        mask,
        zs, ys, xs,
        speed.expand(-1, -1, Z, Y, X),
        sin_d.expand(-1, -1, Z, Y, X),
        cos_d.expand(-1, -1, Z, Y, X),
        scenario_planes(batch, grid_shape, device),
    ], dim=1)  # (B, GINO_INPUT_CHANNELS, Z, Y, X)
    return inp, target


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)

    index_path = Path(cfg["index"])
    ds_full = LAATDataset(
        index_path,
        variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
        crop_z=tuple(cfg.get("crop_z", (0, 32))),
        crop_xy=cfg.get("crop_xy"),
    )
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    train_ds = torch.utils.data.Subset(ds_full, splits["train"])
    val_ds = torch.utils.data.Subset(ds_full, splits["val"])
    test_ds = torch.utils.data.Subset(ds_full, splits["test"])
    train_dl = DataLoader(train_ds, batch_size=cfg.get("batch_size", 1), shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    in_ch = resolve_in_channels(cfg, GINO_INPUT_CHANNELS)
    model = GINOLite(
        geom_in_ch=in_ch,
        out_ch=4,
        latent_ch=cfg.get("latent_channels", 16),
        n_modes=tuple(cfg.get("n_modes", (16, 16, 8))),
        hidden_channels=cfg.get("hidden_channels", 32),
        n_layers=cfg.get("n_layers", 4),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)

    first = ds_full[0]
    grid_shape = tuple(first["field"].shape[-3:])
    print(f"[gino] n_train={len(train_ds)} n_val={len(val_ds)} n_test={len(test_ds)} grid={grid_shape}", flush=True)

    best_val = float("inf")
    hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        t0 = time.time()
        for bi, batch in enumerate(train_dl):
            inp, tgt = build_gino_input(batch, grid_shape, device)
            if ep == 0 and bi == 0:
                print(f"[gino] first batch inp={tuple(inp.shape)} tgt={tuple(tgt.shape)}", flush=True)
            opt.zero_grad(set_to_none=True)
            pred = model(inp)
            loss = F.l1_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_dl))
        print(f"[gino] ep={ep} train_l1={tr_loss:.4f} dt={time.time()-t0:.1f}s", flush=True)

        if (ep + 1) % cfg.get("val_every", 2) == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                if len(val_dl) > 0:
                    vl = 0.0
                    for batch in val_dl:
                        inp, tgt = build_gino_input(batch, grid_shape, device)
                        pred = model(inp)
                        vl += F.l1_loss(pred, tgt).item()
                    vl /= len(val_dl)
                else:
                    vl = tr_loss
            hist.append({"epoch": ep, "train_l1": tr_loss, "val_l1": vl})
            if vl < best_val:
                best_val = vl
                torch.save(model.state_dict(), out_dir / "best.pt")

    # strict=True: this checkpoint was written by this very run, so a key
    # mismatch means the architecture drifted mid-run and the reported metrics
    # would come from a partly random network (the T1-02 failure mode).
    sd = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    # Some torch versions round-trip the OrderedDict _metadata attribute into a
    # literal key, which strict loading rejects; only the literal key is dropped.
    if isinstance(sd, dict):
        sd.pop("_metadata", None)
    model.load_state_dict(sd, strict=True)
    model.eval()
    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds_full)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_gino_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                pred = model(inp)
            records.append(evaluate_field(pred[0, :3], tgt[0, :3],
                                          mask=batch["mask"][0],
                                          norm_stats=norm_stats))

    summary = {
        "val_best_l1": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(test_ds),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
