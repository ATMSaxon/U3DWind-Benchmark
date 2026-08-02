"""B5l: Physics-informed reconstruction with incompressibility penalty.

Masked-UNet backbone (coarse-input variant) with a training loss that adds:
  - MAE over fluid voxels (base term)
  - ``|| div(u) ||_2^2`` on interior voxels (incompressibility)
  - ``|| u(x_i) - y_i ||_2^2`` at sensor voxels (observation fit)

All terms are computed at the coarse grid used by the UNet so peak GPU memory
stays bounded on the ~32x831x954 LAAT volumes. The prediction is upsampled
to full resolution at test time for evaluation.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import load_task5, save_summary, aggregate_metrics, \
    eval_sample, apply_fluid_mask, enable_train_n_s_tiers, \
    maybe_sensor_efficiency, sweep_protocol, \
    sweep_summary_fields, AMPContext, coarse_scatter, coarse_target
from models.task3_sensors.b5h_masked_unet import MaskedUNet3D


def _divergence(u: torch.Tensor, dx: float, dz: float) -> torch.Tensor:
    """u: (B, 3, Z, Y, X). Return div(u) on interior voxels (B, Z-2, Y-2, X-2)."""
    dudx = (u[:, 0, :, :, 2:] - u[:, 0, :, :, :-2]) / (2 * dx)
    dvdy = (u[:, 1, :, 2:, :] - u[:, 1, :, :-2, :]) / (2 * dx)
    dwdz = (u[:, 2, 2:, :, :] - u[:, 2, :-2, :, :]) / (2 * dz)
    mn = min(dudx.shape[-3], dvdy.shape[-3], dwdz.shape[-3])
    my = min(dudx.shape[-2], dvdy.shape[-2], dwdz.shape[-2])
    mx = min(dudx.shape[-1], dvdy.shape[-1], dwdz.shape[-1])
    return (dudx[:, :mn, :my, :mx] + dvdy[:, :mn, :my, :mx] + dwdz[:, :mn, :my, :mx])


def _build_coarse_input(batch, device, coarse_shape):
    B = batch["field"].shape[0]
    Z, Y, X = batch["field"].shape[-3:]
    cz = min(int(coarse_shape[0]), Z)
    cy = min(int(coarse_shape[1]), Y)
    cx = min(int(coarse_shape[2]), X)
    scatters, masks = [], []
    for b in range(B):
        s = {"field": batch["field"][b], "fluid": batch["fluid"][b],
             "sensor_grid_idx": batch["sensor_grid_idx"][b],
             "sensor_vals": batch["sensor_vals"][b]}
        sc, mk = coarse_scatter(s, (cz, cy, cx))
        scatters.append(sc); masks.append(mk)
    sc = torch.stack(scatters, dim=0).to(device)
    mk = torch.stack(masks, dim=0).to(device)
    return torch.cat([sc, mk], dim=1), (cz, cy, cx)


def _sensor_fit_loss_coarse(pred_c, batch, device, coarse_shape, orig_shape):
    """MSE between coarse-grid prediction at sensor voxels and observed values.

    Sensor voxel indices are mapped from the full-res grid down to the coarse
    grid by the same nearest-neighbour rule used in ``coarse_scatter``."""
    Z, Y, X = orig_shape
    Cz, Cy, Cx = coarse_shape
    B = pred_c.shape[0]
    total = pred_c.new_zeros(())
    n = 0
    for b in range(B):
        idx = batch["sensor_grid_idx"][b]
        val = batch["sensor_vals"][b].to(device).float()
        iz = (idx[:, 0].float() * (Cz / max(Z, 1))).long().clamp_max(Cz - 1).to(device)
        iy = (idx[:, 1].float() * (Cy / max(Y, 1))).long().clamp_max(Cy - 1).to(device)
        ix = (idx[:, 2].float() * (Cx / max(X, 1))).long().clamp_max(Cx - 1).to(device)
        at_sensor = torch.stack([pred_c[b, 0, iz, iy, ix],
                                 pred_c[b, 1, iz, iy, ix],
                                 pred_c[b, 2, iz, iy, ix]], dim=-1)
        total = total + ((at_sensor - val) ** 2).mean()
        n += 1
    return total / max(n, 1)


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
    amp = AMPContext(enabled=bool(cfg.get("amp", True)) and device.type == "cuda",
                     device_type=device.type)
    scaler = amp.scaler()
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)),
                            weight_decay=1e-5)
    from torch.utils.data import DataLoader, Subset
    bs = int(cfg.get("batch_size", 1))
    train_dl = DataLoader(Subset(ds, splits["train"]), batch_size=bs, shuffle=True)
    val_dl = DataLoader(Subset(ds, splits["val"]), batch_size=1, shuffle=False)
    w_div = float(cfg.get("w_div", 0.1))
    w_fit = float(cfg.get("w_fit", 1.0))
    epochs = int(cfg.get("epochs", 40))
    warmup = int(cfg.get("warmup_epochs", max(5, epochs // 4)))
    # Like-for-like sweep protocol (T3-04): see _common.sweep_protocol.
    protocol = sweep_protocol(cfg, trained=True)
    enable_train_n_s_tiers(ds, protocol, bs)
    best_score = float("inf"); best_state = None; history = []
    for ep in range(epochs):
        model.train(); tr = 0.0; t0 = time.time()
        for batch in train_dl:
            inp, coarse_used = _build_coarse_input(batch, device, coarse_shape)
            orig_shape = tuple(batch["field"].shape[-3:])
            tgt = batch["field"].to(device).float()
            fluid = batch["fluid"].to(device).float()
            tgt_c, fluid_c = coarse_target(tgt, fluid, coarse_used)
            fluid_c1 = fluid_c.unsqueeze(1)
            dx = float(batch["dx"][0]); dz = float(batch["dz"][0])
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                pred_c = model.forward_coarse(inp)   # coarse (B, 3, cz, cy, cx)
                # MSE plus relative-L2 magnitude term so the trivial
                # constant-zero prediction is not a local minimum (wind
                # components have zero mean, so MAE alone made it one).
                diff_sq = (pred_c - tgt_c).pow(2) * fluid_c1
                mse = diff_sq.sum() / fluid_c1.sum().clamp_min(1.0) / 3
                tgt_sq = (tgt_c.pow(2) * fluid_c1).sum().clamp_min(1e-6)
                rel = diff_sq.sum() / tgt_sq
                div = _divergence(pred_c, dx, dz)
                div_loss = (div ** 2).mean()
                fit = _sensor_fit_loss_coarse(pred_c, batch, device,
                                              coarse_used, orig_shape)
                loss = mse + rel + w_div * div_loss + w_fit * fit
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr += float(loss.item())
        tr /= max(1, len(train_dl))
        vl = tr
        if len(val_dl) > 0:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for batch in val_dl:
                    inp, coarse_used = _build_coarse_input(batch, device, coarse_shape)
                    tgt = batch["field"].to(device).float()
                    fluid = batch["fluid"].to(device).float()
                    tgt_c, fluid_c = coarse_target(tgt, fluid, coarse_used)
                    fluid_c1 = fluid_c.unsqueeze(1)
                    pred_c = model.forward_coarse(inp)
                    vs += float((((pred_c - tgt_c).abs() * fluid_c1).sum() /
                                 fluid_c1.sum().clamp_min(1.0)).item() / 3)
            vl = vs / len(val_dl)
        history.append({"epoch": ep, "train_loss": tr, "val_loss": vl, "dt": time.time() - t0})
        score = 0.5 * tr + 0.5 * vl
        if ep >= warmup and score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    best_val = best_score
    ds.set_train_n_s_tiers(None)     # evaluation runs at the configured n_s

    model.eval()
    def predict_one(sample):
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
        with torch.no_grad():
            inp, coarse_used = _build_coarse_input(batch, device, coarse_shape)
            Z, Y, X = sample["field"].shape[-3:]
            pred = model.forward_coarse(inp, out_shape=(Z, Y, X))
        return apply_fluid_mask(pred[0].detach().cpu().float(),
                                sample["fluid"].float())

    rows, timings = [], []
    for i in splits["test"]:
        sample = ds[i]
        t0 = time.time()
        pred = predict_one(sample)
        timings.append(time.time() - t0)
        rows.append(eval_sample(pred, sample))
    agg = aggregate_metrics(rows)
    curve, protocol = maybe_sensor_efficiency(ds, splits["test"], predict_one,
                                              cfg, trained=True)
    summary = {"baseline": "pi_reconstruct", "best_val_loss": float(best_val),
               "history": history, "n_test": len(splits["test"]),
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)
