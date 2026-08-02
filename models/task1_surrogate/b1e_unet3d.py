"""B1e: 3D UNet surrogate for the wind-field surrogate task (Task 1).

Follows Cicek et al. 2016. Inputs: voxelised geometry mask (1 ch) + inflow
broadcast channels (sin/cos direction + speed, broadcast to 3D) + the seasonal
scenario one-hot (3 ch). Outputs: 4 channels (u, v, w, k).

``build_input`` here is the shared Task 1 input builder: every grid baseline
imports it (or the ``scenario_planes`` helper) so the conditioning layout can
only be changed in one place.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def conv3d_block(ci: int, co: int, gn: int = 8) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(ci, co, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(min(gn, co), co),
        nn.SiLU(inplace=True),
        nn.Conv3d(co, co, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(min(gn, co), co),
        nn.SiLU(inplace=True),
    )


class UNet3D(nn.Module):
    def __init__(self, in_ch: int = 4, out_ch: int = 4, base: int = 32, depth: int = 4):
        super().__init__()
        self.depth = depth
        chans = [base * (2 ** i) for i in range(depth + 1)]
        self.inc = conv3d_block(in_ch, chans[0])
        self.downs = nn.ModuleList([conv3d_block(chans[i], chans[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool3d(2)
        self.ups = nn.ModuleList(
            [nn.ConvTranspose3d(chans[i + 1], chans[i], kernel_size=2, stride=2) for i in range(depth - 1, -1, -1)]
        )
        self.up_blocks = nn.ModuleList(
            [conv3d_block(chans[i + 1], chans[i]) for i in range(depth - 1, -1, -1)]
        )
        self.outc = nn.Conv3d(chans[0], out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for i in range(self.depth):
            skips.append(self.downs[i](self.pool(skips[-1])))
        h = skips[-1]
        for k in range(self.depth):
            up = self.ups[k](h)
            skip = skips[self.depth - 1 - k]
            # pad if shape mismatch (strided up may differ by 1)
            if up.shape[-3:] != skip.shape[-3:]:
                dz = skip.shape[-3] - up.shape[-3]
                dy = skip.shape[-2] - up.shape[-2]
                dx = skip.shape[-1] - up.shape[-1]
                up = F.pad(up, (0, dx, 0, dy, 0, dz))
            h = self.up_blocks[k](torch.cat([skip, up], dim=1))
        return self.outc(h)


@dataclass
class TrainCfg:
    epochs: int = 60
    batch_size: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    amp: bool = True
    grad_clip: float = 1.0
    val_every: int = 2


# --- Conditioning layout, shared by every Task 1 baseline -------------------
# mask + speed + sin(dir) + cos(dir); the historical four channels.
INFLOW_CHANNELS = 4
# Seasonal scenario one-hot written by LAATDataset (annual / summer / winter).
# Hard-coded rather than imported so this module stays free of the xarray
# import chain; tests/test_task1_model_internals.py asserts the two agree.
SCENARIO_CHANNELS = 3
# What every grid baseline must build its first convolution for.
INPUT_CHANNELS = INFLOW_CHANNELS + SCENARIO_CHANNELS


def resolve_in_channels(cfg: dict, expected: int, key: str = "in_channels") -> int:
    """Return ``expected``, failing loudly if the config states another count.

    The channel count is written into the configs so a checkpoint can be tied
    to the conditioning it was trained with. A config left at the pre-scenario
    count would otherwise build a network that silently ignores the seasonal
    conditioning, which is the failure this whole change exists to remove.
    """
    got = cfg.get(key)
    if got is None:
        return expected
    if int(got) != int(expected):
        raise ValueError(
            f"config {key}={got} but this baseline builds {expected} conditioning "
            f"inputs, of which {SCENARIO_CHANNELS} are the seasonal one-hot. "
            f"Update the config rather than the network, and retrain: an old "
            f"checkpoint is not loadable across a conditioning change.")
    return int(expected)


def scenario_planes(batch: dict, grid_shape: tuple[int, int, int], device) -> torch.Tensor:
    """(B, SCENARIO_CHANNELS, Z, Y, X) broadcast of the seasonal one-hot.

    u06 / u06_summer / u06_winter at one angle used to present a byte-identical
    network input with three different targets, so the best a model could do on
    those three was predict their mean. The one-hot LAATDataset now emits is the
    only thing that tells them apart, hence a missing key is fatal instead of
    being defaulted to 'annual'.
    """
    onehot = batch.get("scenario_onehot")
    if onehot is None:
        raise KeyError(
            "batch has no 'scenario_onehot'; the Task 1 baselines condition on the "
            "seasonal scenario, so the sample must come from a LAATDataset that "
            "emits it (data/laat_dataset.py).")
    onehot = torch.as_tensor(onehot).to(device).float()
    if onehot.dim() == 1:                      # a single un-collated sample
        onehot = onehot.unsqueeze(0)
    if onehot.shape[-1] != SCENARIO_CHANNELS:
        raise ValueError(
            f"scenario one-hot has {onehot.shape[-1]} entries, expected "
            f"{SCENARIO_CHANNELS}; SCENARIO_CHANNELS and data.laat_dataset.SCENARIOS "
            f"have drifted apart.")
    B = onehot.shape[0]
    Z, Y, X = grid_shape
    return onehot.view(B, SCENARIO_CHANNELS, 1, 1, 1).expand(-1, -1, Z, Y, X)


def build_input(batch: dict, grid_shape: tuple[int, int, int], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack geometry mask + broadcast inflow + scenario channels into the input.

    batch["field"]: (B, C=4, Z, Y, X) targets (u, v, w, tke).
    batch["mask"]:  (B, Z, Y, X) solid=1.
    batch["inflow_speed"], ["inflow_direction"]: scalars.
    batch["scenario_onehot"]: (B, 3) seasonal scenario.
    """
    target = batch["field"].to(device)
    mask = batch["mask"].to(device).unsqueeze(1)  # (B, 1, Z, Y, X)
    B = mask.shape[0]
    speed = batch["inflow_speed"].to(device).float().view(B, 1, 1, 1, 1)
    direction = batch["inflow_direction"].to(device).float()
    sin_d = torch.sin(direction * math.pi / 180.0).view(B, 1, 1, 1, 1)
    cos_d = torch.cos(direction * math.pi / 180.0).view(B, 1, 1, 1, 1)
    # broadcast to spatial grid
    Z, Y, X = grid_shape
    speed_bc = speed.expand(-1, -1, Z, Y, X)
    sin_bc = sin_d.expand(-1, -1, Z, Y, X)
    cos_bc = cos_d.expand(-1, -1, Z, Y, X)
    scen_bc = scenario_planes(batch, grid_shape, device)
    inp = torch.cat([mask.float(), speed_bc, sin_bc, cos_bc, scen_bc], dim=1)
    return inp, target   # (B, INPUT_CHANNELS, Z, Y, X)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int, out_dir: Path) -> dict:
    """Top-level runner invoked by scripts/run_benchmark.py for Task 1 B1e."""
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
        crop_z=tuple(cfg.get("crop_z", (0, 33))),
        crop_xy=cfg.get("crop_xy"),
    )
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    train_ds = torch.utils.data.Subset(ds_full, splits["train"])
    val_ds = torch.utils.data.Subset(ds_full, splits["val"])
    test_ds = torch.utils.data.Subset(ds_full, splits["test"])
    train_dl = DataLoader(train_ds, batch_size=cfg.get("batch_size", 1), shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = UNet3D(in_ch=in_ch, out_ch=4, base=cfg.get("base", 32), depth=cfg.get("depth", 4)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.get("amp", True))

    # grid shape from first sample
    first = ds_full[0]
    grid_shape = tuple(first["field"].shape[-3:])

    print(f"[pilot] n_train={len(train_ds)} n_val={len(val_ds)} n_test={len(test_ds)} grid={grid_shape}", flush=True)
    best_val = float("inf")
    hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        ep_t0 = time.time()
        for bi, batch in enumerate(train_dl):
            inp, tgt = build_input(batch, grid_shape, device)
            if ep == 0 and bi == 0:
                print(f"[pilot] first batch inp={tuple(inp.shape)} tgt={tuple(tgt.shape)}", flush=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=cfg.get("amp", True)):
                pred = model(inp)
                loss = F.l1_loss(pred, tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_dl))
        ep_dt = time.time() - ep_t0
        print(f"[pilot] ep={ep} train_l1={tr_loss:.4f} dt={ep_dt:.1f}s", flush=True)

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
                    vl = tr_loss  # fallback when val split empty
            hist.append({"epoch": ep, "train_l1": tr_loss, "val_l1": vl})
            if vl < best_val:
                best_val = vl
                torch.save(model.state_dict(), out_dir / "best.pt")

    # Test evaluation
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False))
    model.eval()
    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds_full)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                pred = model(inp)
            records.append(evaluate_field(pred[0, :3], tgt[0, :3],
                                          mask=batch["mask"][0],
                                          norm_stats=norm_stats))

    summary = {
        "train_final_l1": tr_loss,
        "val_best_l1": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(test_ds),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
