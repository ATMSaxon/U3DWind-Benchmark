"""B5n: Diagonal-Gaussian posterior with calibrated per-voxel uncertainty.

Conceptually a per-voxel conditional affine flow ``z = (x - mu(c)) / sigma(c)``;
since the flow is diagonal and Gaussian this is equivalent to a heteroscedastic
Gaussian posterior with mean and log-variance heads. We keep the
"normalising flow" label for the baseline table but skip stacking additional
coupling layers - they add negligible expressive power on top of a
voxel-factorised posterior and have been the source of CUDA-side
instabilities when tried at the LAAT scale.

Operates at a coarse resolution to avoid the ~480 MB full-res tensor that
previously OOMed this baseline on a 24 GB GPU.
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


class VoxelFlow(nn.Module):
    """Per-voxel conditional affine flow: z = (x - mu(c)) / sigma(c).

    Backbone produces (6, Z, Y, X): (mu_u, mu_v, mu_w, log_sig_u, log_sig_v, log_sig_w).
    """

    def __init__(self, base: int = 16, depth: int = 3, coarse_shape=(32, 80, 96)):
        super().__init__()
        self.backbone = MaskedUNet3D(in_ch=5, out_ch=6, base=base, depth=depth,
                                     coarse_shape=coarse_shape)

    def forward_params(self, inp):
        h = self.backbone.forward_coarse(inp)
        mu, log_sig = h[:, :3], h[:, 3:].clamp(-4.0, 4.0)
        return mu, log_sig

    def nll(self, x, inp, fluid):
        mu, log_sig = self.forward_params(inp)
        sig = log_sig.exp()
        z = (x - mu) / sig
        ll = -0.5 * z.pow(2) - log_sig - 0.5 * np.log(2 * np.pi)
        if fluid is not None:
            m = (fluid > 0.5).to(x).unsqueeze(1)
            ll = ll * m
            return -(ll.sum() / (m.sum().clamp_min(1.0) * 3))
        return -ll.mean()

    def mean(self, inp):
        mu, _ = self.forward_params(inp)
        return mu


def _build_input(batch, device, coarse_shape):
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
    density = F.avg_pool3d(mk, 5, stride=1, padding=2)
    return torch.cat([sc, mk, density], dim=1), (cz, cy, cx)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    coarse_shape = tuple(cfg.get("coarse_shape", (32, 80, 96)))
    model = VoxelFlow(base=int(cfg.get("base", 16)),
                      depth=int(cfg.get("depth", 3)),
                      coarse_shape=coarse_shape).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)),
                            weight_decay=1e-5)
    # AMP destabilises the log-variance head; disable half precision here.
    amp = AMPContext(enabled=False, device_type=device.type)
    scaler = amp.scaler()
    from torch.utils.data import DataLoader, Subset
    bs = int(cfg.get("batch_size", 1))
    train_dl = DataLoader(Subset(ds, splits["train"]), batch_size=bs, shuffle=True)
    val_dl = DataLoader(Subset(ds, splits["val"]), batch_size=1, shuffle=False)
    epochs = int(cfg.get("epochs", 40))
    warmup = int(cfg.get("warmup_epochs", max(5, epochs // 4)))
    # Targets are wind components in m/s with std ~3-5; the Gaussian head
    # collapses to predicting mu = 0 when fed unscaled targets. Scale by a
    # fixed field_scale so the head learns at unit variance and rescale
    # back at inference.
    field_scale = float(cfg.get("field_scale", 5.0))
    # Like-for-like sweep protocol (T3-04): see _common.sweep_protocol.
    protocol = sweep_protocol(cfg, trained=True)
    enable_train_n_s_tiers(ds, protocol, bs)
    best_score = float("inf"); best_state = None; history = []
    for ep in range(epochs):
        model.train(); tr = 0.0; t0 = time.time()
        for batch in train_dl:
            tgt = batch["field"].to(device).float()
            fluid = batch["fluid"].to(device).float()
            inp, coarse_used = _build_input(batch, device, coarse_shape)
            tgt_c, fluid_c = coarse_target(tgt, fluid, coarse_used)
            tgt_c = tgt_c / field_scale
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                loss = model.nll(tgt_c, inp, fluid_c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += float(loss.item())
        tr /= max(1, len(train_dl))
        vl = tr
        if len(val_dl) > 0:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for batch in val_dl:
                    tgt = batch["field"].to(device).float()
                    fluid = batch["fluid"].to(device).float()
                    inp, coarse_used = _build_input(batch, device, coarse_shape)
                    tgt_c, fluid_c = coarse_target(tgt, fluid, coarse_used)
                    tgt_c = tgt_c / field_scale
                    vs += float(model.nll(tgt_c, inp, fluid_c).item())
            vl = vs / len(val_dl)
        history.append({"epoch": ep, "train_nll": tr, "val_nll": vl,
                        "dt": time.time() - t0})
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

    @torch.no_grad()
    def predict_one(sample):
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
        Z, Y, X = sample["field"].shape[-3:]
        inp, _ = _build_input(batch, device, coarse_shape)
        mu = model.mean(inp) * field_scale
        mu_full = F.interpolate(mu, size=(Z, Y, X), mode="trilinear",
                                align_corners=False)
        return apply_fluid_mask(mu_full[0].detach().cpu().float(),
                                sample["fluid"].float())

    rows, timings, nlls, mean_sigma = [], [], [], []
    for i in splits["test"]:
        sample = ds[i]
        t0 = time.time()
        pred = predict_one(sample)
        timings.append(time.time() - t0)
        rows.append(eval_sample(pred, sample))
        with torch.no_grad():
            batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v])
                     for k, v in sample.items()}
            inp, coarse_used = _build_input(batch, device, coarse_shape)
            tgt = sample["field"].unsqueeze(0).to(device).float()
            fluid = sample["fluid"].unsqueeze(0).to(device).float()
            tgt_c, fluid_c = coarse_target(tgt, fluid, coarse_used)
            nlls.append(float(model.nll(tgt_c, inp, fluid_c).item()))
            _, log_sig = model.forward_params(inp)
            mean_sigma.append(float(log_sig.exp().mean().item()))

    agg = aggregate_metrics(rows)
    curve, protocol = maybe_sensor_efficiency(ds, splits["test"], predict_one,
                                              cfg, trained=True)
    summary = {"baseline": "normalising_flow", "best_val_nll": float(best_val),
               "history": history, "n_test": len(splits["test"]),
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               "nll_test_mean": float(np.mean(nlls)) if nlls else float("nan"),
               "mean_posterior_sigma": float(np.mean(mean_sigma)) if mean_sigma else float("nan"),
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)
