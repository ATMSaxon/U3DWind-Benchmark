"""B5m: Conditional-score diffusion sampling consistent with sensor observations.

A score-matching UNet is trained on LAAT ground-truth fields at a coarse
resolution (to keep full-res tensors off the GPU). At test time we run a DDPM
reverse-process conditioned on the sensor input stack and project after each
step onto the sensor-equality subspace. The final denoised field is
trilinearly upsampled back to full resolution for evaluation.
"""
from __future__ import annotations

import math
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


def _beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    # Cosine schedule (Nichol and Dhariwal 2021). The linear (1e-4, 0.02) ramp
    # is calibrated for T ~ 1000; at T = 50 it ends at alpha_bar[T-1] = 0.60,
    # so x_T keeps 78% of the signal amplitude during training while the
    # sampler starts from pure N(0, I), the same defect fixed in
    # b1m_diffusion. The floor keeps sqrt(alpha_bar) off machine zero in the
    # x0 reconstruction.
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1.0 + s) * math.pi / 2.0) ** 2
    alpha_bar = (f[1:] / f[0]).clamp(1e-5, 1.0)
    prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
    return (1.0 - alpha_bar / prev).clamp(1e-5, 0.999).float()


def _build_cond(batch, device, coarse_shape):
    """Return (sc (B,3,cz,cy,cx), mask (B,1,cz,cy,cx), coarse_used)."""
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
    return sc, mk, (cz, cy, cx)


def _project_sensors_coarse(x_c, batch, device, coarse_shape, orig_shape):
    """Overwrite coarse-grid prediction at sensor voxels with observed values.

    Sensor indices are mapped from the full-res grid to the coarse grid with
    the same rule used in ``coarse_scatter``."""
    Z, Y, X = orig_shape
    Cz, Cy, Cx = coarse_shape
    B = x_c.shape[0]
    for b in range(B):
        idx = batch["sensor_grid_idx"][b]
        val = batch["sensor_vals"][b].to(device).float()
        iz = (idx[:, 0].float() * (Cz / max(Z, 1))).long().clamp_max(Cz - 1).to(device)
        iy = (idx[:, 1].float() * (Cy / max(Y, 1))).long().clamp_max(Cy - 1).to(device)
        ix = (idx[:, 2].float() * (Cx / max(X, 1))).long().clamp_max(Cx - 1).to(device)
        for c in range(3):
            x_c[b, c, iz, iy, ix] = val[:, c]
    return x_c


class ScoreNet(nn.Module):
    def __init__(self, base: int = 16, depth: int = 3, coarse_shape=(32, 80, 96)):
        super().__init__()
        # 3 (x_t) + 3 (scatter) + 1 (mask) + 1 (t) = 8
        self.unet = MaskedUNet3D(in_ch=8, out_ch=3, base=base, depth=depth,
                                 coarse_shape=coarse_shape)

    def forward_coarse(self, x):
        return self.unet.forward_coarse(x)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, splits = load_task5(cfg, split, held_out_city, seed)
    coarse_shape = tuple(cfg.get("coarse_shape", (32, 80, 96)))
    T = int(cfg.get("T", 50))
    betas = _beta_schedule(T).to(device)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)

    model = ScoreNet(base=int(cfg.get("base", 16)),
                     depth=int(cfg.get("depth", 3)),
                     coarse_shape=coarse_shape).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)),
                            weight_decay=1e-5)
    amp = AMPContext(enabled=bool(cfg.get("amp", True)) and device.type == "cuda",
                     device_type=device.type)
    scaler = amp.scaler()
    from torch.utils.data import DataLoader, Subset
    bs = int(cfg.get("batch_size", 1))
    train_dl = DataLoader(Subset(ds, splits["train"]), batch_size=bs, shuffle=True)
    epochs = int(cfg.get("epochs", 40))
    history = []
    # DDPM noise schedule expects targets with ~unit variance. Wind components
    # in the LAAT release have std ~3-5 m/s, which makes the trained
    # eps-predictor uninformative at inference (the sampler reverts to the
    # noise prior). Pre-scale targets and post-scale predictions by a fixed
    # field_scale so the diffusion runs at unit-variance.
    field_scale = float(cfg.get("field_scale", 5.0))
    # Like-for-like sweep protocol (T3-04): see _common.sweep_protocol.
    protocol = sweep_protocol(cfg, trained=True)
    enable_train_n_s_tiers(ds, protocol, bs)

    for ep in range(epochs):
        model.train(); tr = 0.0; t0 = time.time()
        for batch in train_dl:
            sc, mk, coarse_used = _build_cond(batch, device, coarse_shape)
            tgt = batch["field"].to(device).float()
            fluid = batch["fluid"].to(device).float()
            x0_c, _ = coarse_target(tgt, fluid, coarse_used)     # (B, 3, cz, cy, cx)
            x0_c = x0_c / field_scale
            sc_n = sc / field_scale
            B = x0_c.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            noise = torch.randn_like(x0_c)
            ab = alpha_bar[t].view(B, 1, 1, 1, 1)
            x_t = ab.sqrt() * x0_c + (1 - ab).sqrt() * noise
            t_emb = (t.float() / T).view(B, 1, 1, 1, 1).expand_as(mk)
            inp = torch.cat([x_t, sc_n, mk, t_emb], dim=1)        # (B, 8, cz, cy, cx)
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                # x0-parameterisation: an eps target lets the net copy x_t at
                # high noise (eps ~ x_t when alpha_bar -> 0) and never consult
                # the sensors, which is exactly the flat-tier failure this row
                # showed. Predicting the clean field makes the sensor
                # conditioning the only usable signal where the reverse chain
                # starts.
                x0_pred = model.forward_coarse(inp)
                loss = F.mse_loss(x0_pred, x0_c)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr += float(loss.item())
        tr /= max(1, len(train_dl))
        history.append({"epoch": ep, "train_loss": tr, "dt": time.time() - t0})

    model.eval()
    ds.set_train_n_s_tiers(None)     # evaluation runs at the configured n_s

    @torch.no_grad()
    def predict_one(sample):
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
        Z, Y, X = sample["field"].shape[-3:]
        sc, mk, coarse_used = _build_cond(batch, device, coarse_shape)
        sc_n = sc / field_scale
        cz, cy, cx = coarse_used
        x = torch.randn(1, 3, cz, cy, cx, device=device)
        steps = min(int(cfg.get("infer_steps", 10)), T)
        sched = torch.linspace(T - 1, 0, steps).long()
        for k, t in enumerate(sched):
            t_emb = torch.full_like(mk, float(t) / T)
            inp = torch.cat([x, sc_n, mk, t_emb], dim=1)
            ab = alpha_bar[t]
            # Step to the next timestep of the strided schedule, not to t - 1:
            # the next model call assumes level alpha_bar[sched[k+1]].
            ab_prev = alpha_bar[sched[k + 1]] if k + 1 < steps \
                else torch.tensor(1.0, device=device)
            # x0-parameterised net: the clean-field estimate is the forward
            # pass itself, with no 1/sqrt(alpha_bar) amplification; the clamp
            # bounds it to the physical range (4 * field_scale = 20 m/s).
            x0_hat = model.forward_coarse(inp).clamp(-4.0, 4.0)
            # Project sensor observations (in m/s) back into the unit-variance
            # working domain.
            x0_hat = _project_sensors_coarse(x0_hat * field_scale, batch, device,
                                             coarse_used, (Z, Y, X)) / field_scale
            if k + 1 < steps:
                # DDIM (eta = 0): carry the implied noise direction forward
                # instead of redrawing it. Fresh noise each step discards what
                # the chain has inferred, which a weakly conditioned x0 net
                # never recovers from at 10 strided steps.
                eps_impl = (x - ab.sqrt() * x0_hat) \
                    / (1 - ab).sqrt().clamp_min(1e-6)
                x = ab_prev.sqrt() * x0_hat + (1 - ab_prev).sqrt() * eps_impl
            else:
                x = x0_hat
        # rescale + upsample to full res
        x = x * field_scale
        x_full = F.interpolate(x, size=(Z, Y, X), mode="trilinear", align_corners=False)
        return apply_fluid_mask(x_full[0].detach().cpu().float(),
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
    summary = {"baseline": "cond_diffusion", "T": T,
               "n_test": len(splits["test"]), "history": history,
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)
