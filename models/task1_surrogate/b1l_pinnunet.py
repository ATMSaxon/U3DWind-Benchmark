"""B1l: Physics-informed UNet3D. Adds an incompressibility penalty to the data loss.

Loss = L1(pred, target) + lambda_div * mean |div u_pred|, where div u is
evaluated with second-order central differences at a single shared cell centre,
on the DE-NORMALISED velocity in m/s and with the case's own metre spacings.

The three predecessors of that sentence were all wrong at once and the penalty
was inert (0.009 percent of the loss):

  * each partial was taken at a different cell centre (du/dx at x+1, dv/dy at
    y+1, dw/dz at z+1), so the sum did not vanish even for an exactly
    solenoidal field and the "residual" was mostly a stencil offset;
  * the differences were taken on z-scored channels, which weights term c by
    1/std_c and makes the sum a weighted combination rather than a divergence;
  * a single dx = 40.0 m stood in for all three axes although the corpus lattice
    is 40.1031 m and the vertical step is read from the file.
"""
from __future__ import annotations

import json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.task1_surrogate._grid import spacing_m
from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, UNet3D, build_input, resolve_in_channels)


def divergence_field(vel: torch.Tensor, dz: float, dy: float, dx: float) -> torch.Tensor:
    """div u on the shared interior of a (B, 3, Z, Y, X) field in m/s.

    Every partial is evaluated at the same cell (z, y, x) of the interior
    ``[1:-1, 1:-1, 1:-1]``, so a discretely solenoidal field gives exactly zero
    up to floating point. Returns (B, Z-2, Y-2, X-2) in 1/s.
    """
    if vel.dim() != 5 or vel.shape[1] < 3:
        raise ValueError("divergence_field expects (B, >=3, Z, Y, X)")
    if min(vel.shape[-3:]) < 3:
        raise ValueError(f"need at least 3 cells on every axis, got {tuple(vel.shape[-3:])}")
    u, v, w = vel[:, 0], vel[:, 1], vel[:, 2]
    du_dx = (u[:, 1:-1, 1:-1, 2:] - u[:, 1:-1, 1:-1, :-2]) / (2.0 * dx)
    dv_dy = (v[:, 1:-1, 2:, 1:-1] - v[:, 1:-1, :-2, 1:-1]) / (2.0 * dy)
    dw_dz = (w[:, 2:, 1:-1, 1:-1] - w[:, :-2, 1:-1, 1:-1]) / (2.0 * dz)
    return du_dx + dv_dy + dw_dz


def divergence_l1(vel: torch.Tensor, dz: float = 40.1031, dy: float | None = None,
                  dx: float | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean |div u| in 1/s over the interior, optionally over fluid cells only.

    ``mask`` is the (B, Z, Y, X) solid mask (1 = solid). A cell is scored only
    when it and the six neighbours its stencil reads are all fluid, because the
    continuity equation says nothing about a difference taken across a wall.
    """
    dy = dz if dy is None else dy
    dx = dz if dx is None else dx
    d = divergence_field(vel, dz, dy, dx).abs()
    if mask is None:
        return d.mean()
    m = mask.to(d.dtype)
    if m.dim() == 5:                     # tolerate a (B, 1, Z, Y, X) channel axis
        m = m[:, 0]
    fluid = 1.0 - m
    ok = (fluid[:, 1:-1, 1:-1, 1:-1]
          * fluid[:, 1:-1, 1:-1, 2:] * fluid[:, 1:-1, 1:-1, :-2]
          * fluid[:, 1:-1, 2:, 1:-1] * fluid[:, 1:-1, :-2, 1:-1]
          * fluid[:, 2:, 1:-1, 1:-1] * fluid[:, :-2, 1:-1, 1:-1])
    denom = ok.sum().clamp_min(1.0)
    return (d * ok).sum() / denom


def denormalise_velocity(pred: torch.Tensor, norm_stats: dict | None) -> torch.Tensor:
    """(B, 3, Z, Y, X) prediction back in m/s.

    The additive mean is irrelevant to a derivative but is kept so the tensor
    that enters the penalty is literally the velocity field, not a shifted one.
    """
    if not norm_stats:
        return pred
    std = torch.as_tensor(norm_stats["std"], dtype=pred.dtype,
                          device=pred.device)[:3].view(1, 3, 1, 1, 1).clamp_min(1e-6)
    mean = torch.as_tensor(norm_stats["mean"], dtype=pred.dtype,
                           device=pred.device)[:3].view(1, 3, 1, 1, 1)
    return pred * std + mean


def train_and_evaluate(cfg, split, held_out_city, seed, out_dir):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lam = float(cfg.get("lambda_div", 10.0))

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

    norm_stats = dataset_norm_stats(ds)
    dz, dy, dx = spacing_m(ds, cfg)
    print(f"[pinn] continuity stencil on dz={dz:.4f} dy={dy:.4f} dx={dx:.4f} m, "
          f"lambda_div={lam}", flush=True)

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = UNet3D(in_ch=in_ch, out_ch=4, base=cfg.get("base", 16), depth=cfg.get("depth", 3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.get("amp", True))

    grid_shape = tuple(ds[0]["field"].shape[-3:])
    best_val = float("inf")
    hist = []
    div_final = float("nan")
    frac_final = float("nan")
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr = 0.0; div_sum = 0.0; t0 = time.time()
        for batch in train_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            solid = batch["mask"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=cfg.get("amp", True)):
                pred = model(inp)
                data = F.l1_loss(pred, tgt)
                vel = denormalise_velocity(pred[:, :3].float(), norm_stats)
                div = divergence_l1(vel, dz, dy, dx, mask=solid)
                loss = data + lam * div
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr += data.item(); div_sum += div.item()
        tr /= max(1, len(train_dl)); div_sum /= max(1, len(train_dl))
        # The share the penalty actually holds in the objective is the number
        # the old lambda_div=0.1 got wrong by four orders of magnitude, so it is
        # logged every epoch and stamped into summary.json.
        frac = (lam * div_sum) / max(tr + lam * div_sum, 1e-12)
        div_final, frac_final = div_sum, frac
        print(f"[pinn] ep={ep} train_l1={tr:.4f} div={div_sum:.5f} 1/s "
              f"div_share={frac:.3f} dt={time.time()-t0:.1f}s", flush=True)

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
            hist.append({"epoch": ep, "train_l1": tr, "train_div_per_s": div_sum,
                         "div_loss_fraction": frac, "val_l1": vl})
            if vl < best_val:
                best_val = vl
                torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False))
    model.eval()
    records = []
    timings = []
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                pred = model(inp)
            rec = evaluate_field(pred[0, :3], tgt[0, :3],
                                 mask=batch["mask"][0],
                                 norm_stats=norm_stats)
            # the physics claim is about the prediction, so the residual it is
            # judged on is reported per test case next to the error metrics
            vel = denormalise_velocity(pred[:, :3].float(), norm_stats)
            rec["div_per_s"] = float(divergence_l1(vel, dz, dy, dx,
                                                   mask=batch["mask"].to(device)))
            tvel = denormalise_velocity(tgt[:, :3].float(), norm_stats)
            rec["div_per_s_reference"] = float(divergence_l1(tvel, dz, dy, dx,
                                                             mask=batch["mask"].to(device)))
            records.append(rec)

    summary = {
        "val_best_l1": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        "lambda_div": lam,
        "train_div_final_per_s": div_final,
        "div_loss_fraction_final": frac_final,
        # dict, not scalars: scripts/aggregate_tables.py promotes every scalar
        # summary key to a metric column, and in python a bool is a scalar
        "continuity": {
            "units": "1/s",
            "on_denormalised_velocity": True,
            "grid_spacing_m": {"dz": dz, "dy": dy, "dx": dx},
            "masked_to_fluid_interior": True,
            "stencil": "central differences co-located on [1:-1, 1:-1, 1:-1]",
        },
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
