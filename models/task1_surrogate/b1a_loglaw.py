"""B1a: Log-law inflow projection baseline.

No training. For each test case, project the inflow reference speed through the
log-law profile and broadcast over the fluid cells; zero in solid cells.

    u(z) = u_ref * ln(z/z0) / ln(z_ref/z0)
    direction from inflow_direction.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from data.laat_dataset import LAATDataset
from data.splits import split_cases
from models.task1_surrogate._eval import (
    dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)


def case_z_levels(ds: LAATDataset, i: int) -> np.ndarray:
    """Cell-centre heights in metres for case ``i``, read from its own coordinates.

    The former ``dz=40.0`` default was the retired uniform-lattice assumption.
    The corpus actually spans two lattices (39.65 m and 40.10 m) and, more
    importantly, the vertical origin is not zero (15.2 m on one, 24.3 m on the
    other), so ``(arange(Z)+0.5)*dz`` puts the whole profile on the wrong
    heights. The log law is strongly curved near the ground, so that offset is
    not a second-order error.
    """
    entry = ds.index["cases"][i]
    with xr.open_dataset(entry["path"]) as nc:
        z = nc["z"].values.astype("float64")
    if ds.crop_z is not None:
        z0, z1 = ds.crop_z
        z = z[z0:z1]
    return z


def predict(inflow_speed: float, inflow_dir_deg: float, mask: torch.Tensor,
            z_ref: float = 10.0, z0: float = 1.0, dz: float = 40.0,
            z_levels: np.ndarray | None = None) -> torch.Tensor:
    """Return 3D3C velocity + zero TKE on the grid, shape (4, Z, Y, X)."""
    Z, Y, X = mask.shape
    if z_levels is not None:
        zs = torch.as_tensor(np.asarray(z_levels, dtype="float32"), device=mask.device)
    else:
        zs = (torch.arange(Z, device=mask.device).float() + 0.5) * dz
    scaling = torch.log(torch.clamp(zs / z0, min=1.1)) / math.log(max(z_ref / z0, 1.1))
    theta = math.radians(inflow_dir_deg)
    u_mag = inflow_speed * scaling  # (Z,)
    u_x = -u_mag.view(Z, 1, 1) * math.cos(theta)  # wind FROM direction -> flow TO opposite
    u_y = -u_mag.view(Z, 1, 1) * math.sin(theta)
    u_x = u_x.expand(Z, Y, X)
    u_y = u_y.expand(Z, Y, X)
    u_z = torch.zeros((Z, Y, X), device=mask.device)
    k_field = torch.zeros((Z, Y, X), device=mask.device)
    solid = mask.bool()
    u_x = torch.where(solid, torch.zeros_like(u_x), u_x)
    u_y = torch.where(solid, torch.zeros_like(u_y), u_y)
    return torch.stack([u_x, u_y, u_z, k_field], dim=0)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int, out_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index_path = Path(cfg["index"])
    ds = LAATDataset(
        index_path,
        variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
        crop_z=tuple(cfg.get("crop_z", (0, 32))),
        crop_xy=cfg.get("crop_xy"),
    )
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)

    # LAATDataset z-scores the target with the corpus norm_stats. This baseline
    # is the only task-1 model that emits physical m/s instead of learning in
    # the dataset's own units, so its prediction has to be put through the same
    # transform or every metric compares m/s against standard deviations. Left
    # unfixed it reports rel_l2 ~ 10 while kriging, which fits from the same
    # normalised data, reports ~1.1.
    norm_mean = norm_std = None
    if ds.normalize and ds.norm_stats is not None:
        norm_mean = torch.tensor(ds.norm_stats["mean"], dtype=torch.float32,
                                 device=device).view(-1, 1, 1, 1)
        norm_std = torch.tensor(ds.norm_stats["std"], dtype=torch.float32,
                                device=device).view(-1, 1, 1, 1).clamp_min(1e-6)

    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds)
    for i in splits["test"]:
        s = ds[i]
        tgt = s["field"].to(device)
        mask = s["mask"].to(device)
        z_lev = case_z_levels(ds, i)
        with timed_forward(timings, device):
            pred = predict(s["inflow_speed"], s["inflow_direction"], mask, z_levels=z_lev)
            if norm_mean is not None:
                pred = (pred - norm_mean) / norm_std
        records.append(evaluate_field(pred[:3], tgt[:3], mask=mask,
                                      norm_stats=norm_stats))

    summary = {
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
