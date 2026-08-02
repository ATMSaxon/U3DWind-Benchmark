"""B1m: Conditional 3D diffusion surrogate (DDPM).

Cosine noise schedule. Conditioning on (mask, inflow speed/direction,
seasonal scenario) is done by channel concatenation. Backbone: reuse UNet3D.
Training: predict noise epsilon. Inference: start from pure Gaussian noise
and denoise for T steps conditioned on geometry + inflow.

Aggressive simplifications vs. a research-grade conditional diffusion:
  * 200 denoising steps (vs. 1000), which is the shortest schedule that still
    reaches a terminal alpha_bar small enough for the sampler to start where
    training ended; see make_schedule.
  * FP32 only (AMP off), tiny DDPMs diverge under FP16 on our scale.
  * batch_size = 1, base=16, depth=3, matches the UNet3D baseline.
  * 40 epochs, enough for a surrogate-quality pilot.

This baseline is demonstration tier (G11). That is a licence to keep it small,
not a licence to keep it broken: with the retired T=20 linear schedule the
terminal alpha_bar was 0.8168, so x_T still held about 90 percent of the signal
amplitude while ddpm_sample started from pure N(0, I). The reverse chain was
denoising an input the model had never been trained on, which is why it scored
rel_l2 1.19, worse than predicting the corpus mean.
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
    INPUT_CHANNELS, UNet3D, build_input, resolve_in_channels)


# The sampler starts at x_T ~ N(0, I), so the training marginal at t = T-1 has
# to be N(0, I) too. That holds only when alpha_bar[T-1] is negligible; anything
# above this bound leaves signal in x_T that the sampler never supplies.
TERMINAL_ALPHA_BAR_MAX = 1e-3
# Floor on alpha_bar so the last reverse step does not divide by sqrt(alpha_T)
# with alpha_T at machine zero. 1e-5 is four orders below the training signal
# and still two orders below the bound above.
TERMINAL_ALPHA_BAR_FLOOR = 1e-5
# Bound on the per-step clean-field estimate, in z-scored units. Corpus
# velocity extremes sit within a few sigma, so +-8 clips nothing physical
# while capping how far one bad eps estimate can throw the chain.
X0_CLAMP = 8.0


def make_schedule(T: int, device, kind: str = "cosine", beta_start=1e-4, beta_end=2e-2,
                  s: float = 0.008):
    """Return (betas, alphas, alpha_bar) with a genuinely noisy terminal step.

    ``kind='cosine'`` is the Nichol and Dhariwal (2021) schedule, whose
    alpha_bar reaches zero at t = T for any T, so a short chain is still
    terminal-SNR correct. ``kind='linear'`` is kept for ablations and only
    works once T and beta_end are large enough; the assertion below refuses the
    combination that produced the broken row rather than letting it run.
    """
    if T < 2:
        raise ValueError("diffusion_steps must be at least 2")
    if kind == "cosine":
        t = torch.arange(T + 1, device=device, dtype=torch.float64) / T
        f = torch.cos((t + s) / (1.0 + s) * math.pi / 2.0) ** 2
        alpha_bar = (f[1:] / f[0]).clamp(min=TERMINAL_ALPHA_BAR_FLOOR, max=1.0)
    elif kind == "linear":
        betas = torch.linspace(beta_start, beta_end, T, device=device, dtype=torch.float64)
        alpha_bar = torch.cumprod(1.0 - betas, dim=0).clamp(min=TERMINAL_ALPHA_BAR_FLOOR)
    else:
        raise ValueError(f"unknown diffusion schedule {kind!r}")
    prev = torch.cat([torch.ones(1, device=device, dtype=alpha_bar.dtype), alpha_bar[:-1]])
    alphas = (alpha_bar / prev).clamp(1e-5, 1.0)
    betas = 1.0 - alphas
    if float(alpha_bar[-1]) > TERMINAL_ALPHA_BAR_MAX:
        raise ValueError(
            f"schedule {kind!r} with T={T} ends at alpha_bar={float(alpha_bar[-1]):.4f}, "
            f"so x_T keeps {float(alpha_bar[-1]) ** 0.5:.2%} of the signal amplitude while "
            f"the sampler starts from pure noise. Use the cosine schedule, or raise "
            f"diffusion_steps / beta_end until alpha_bar[-1] < {TERMINAL_ALPHA_BAR_MAX}.")
    return betas.float(), alphas.float(), alpha_bar.float()


class CondDiffusionUNet(nn.Module):
    """UNet3D that takes (noisy_target, cond_channels, t_embed) and predicts noise."""
    def __init__(self, cond_ch=INPUT_CHANNELS, out_ch=4, base=16, depth=3, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.t_embed = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        # Input = noisy target (4 ch) + cond (INPUT_CHANNELS) + time (1 ch)
        self.unet = UNet3D(in_ch=out_ch + cond_ch + 1, out_ch=out_ch, base=base, depth=depth)

    def _sinusoidal_t_embed(self, t):
        half = self.t_dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000.0) / half))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=1)  # (B, t_dim)
        if emb.shape[1] < self.t_dim:
            emb = F.pad(emb, (0, self.t_dim - emb.shape[1]))
        return emb

    def forward(self, x_t, cond, t):
        emb = self.t_embed(self._sinusoidal_t_embed(t))       # (B, t_dim)
        # reduce to a scalar per sample and broadcast as a channel
        t_scalar = emb.mean(dim=1, keepdim=True)              # (B, 1)
        B = x_t.shape[0]; Z, Y, X = x_t.shape[-3:]
        t_bc = t_scalar.view(B, 1, 1, 1, 1).expand(-1, 1, Z, Y, X)
        h = torch.cat([x_t, cond, t_bc], dim=1)
        return self.unet(h)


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
    T = int(cfg.get("diffusion_steps", 200))
    schedule = str(cfg.get("schedule", "cosine"))
    betas, alphas, alpha_bar = make_schedule(T, device, kind=schedule)

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = CondDiffusionUNet(cond_ch=in_ch, out_ch=4,
                              base=cfg.get("base", 16), depth=cfg.get("depth", 3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)

    print(f"[diff] n_train={len(splits['train'])} n_val={len(splits['val'])} "
          f"n_test={len(splits['test'])} grid={grid_shape} T={T} schedule={schedule} "
          f"alpha_bar[-1]={float(alpha_bar[-1]):.2e}", flush=True)

    best_val = float("inf"); hist = []
    epochs = int(cfg.get("epochs", 40))
    for ep in range(epochs):
        model.train()
        tr = 0.0; t0 = time.time()
        for batch in train_dl:
            cond, tgt = build_input(batch, grid_shape, device)  # cond=(B,in_ch,...); tgt=(B,4,...)
            B = tgt.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            noise = torch.randn_like(tgt)
            ab = alpha_bar[t].view(B, 1, 1, 1, 1)
            x_t = ab.sqrt() * tgt + (1 - ab).sqrt() * noise
            opt.zero_grad(set_to_none=True)
            eps_pred = model(x_t, cond, t)
            loss = F.mse_loss(eps_pred, noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += loss.item()
        tr /= max(1, len(train_dl))
        print(f"[diff] ep={ep} train_mse={tr:.4f} dt={time.time()-t0:.1f}s", flush=True)

        if (ep + 1) % cfg.get("val_every", 2) == 0 or ep == epochs - 1:
            # Validation by noise-prediction MSE (fast)
            model.eval()
            with torch.no_grad():
                if len(val_dl) > 0:
                    vl = 0.0
                    for batch in val_dl:
                        cond, tgt = build_input(batch, grid_shape, device)
                        B = tgt.shape[0]
                        t = torch.randint(0, T, (B,), device=device)
                        noise = torch.randn_like(tgt)
                        ab = alpha_bar[t].view(B, 1, 1, 1, 1)
                        x_t = ab.sqrt() * tgt + (1 - ab).sqrt() * noise
                        eps_pred = model(x_t, cond, t)
                        vl += F.mse_loss(eps_pred, noise).item()
                    vl /= len(val_dl)
                else:
                    vl = tr
            hist.append({"epoch": ep, "train_mse": tr, "val_mse": vl})
            if vl < best_val:
                best_val = vl
                torch.save(model.state_dict(), out_dir / "best.pt")

    # Inference: denoise from pure noise, T steps. This start is in the
    # training distribution only because alpha_bar[T-1] is now negligible;
    # make_schedule refuses any schedule where it is not.
    @torch.no_grad()
    def ddpm_sample(cond):
        B = cond.shape[0]
        x = torch.randn(B, 4, *grid_shape, device=device)
        for ti in reversed(range(T)):
            t = torch.full((B,), ti, device=device, dtype=torch.long)
            eps = model(x, cond, t)
            ab = alpha_bar[ti]
            ab_prev = alpha_bar[ti - 1] if ti > 0 else x.new_tensor(1.0)
            # x0-parameterised update (as b5m_cond_diffusion): the eps-form
            # carries the state through a cumulative 1/sqrt(alpha) gain of
            # 1/sqrt(alpha_bar[-1]) ~ 316 on this schedule, so any systematic
            # eps error compounds until the output is tens of times the data
            # scale. Re-noising the clamped x0 estimate re-anchors the
            # marginal at every step instead; TERMINAL_ALPHA_BAR_FLOOR keeps
            # the divisor away from zero.
            x0_hat = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            x0_hat = x0_hat.clamp(-X0_CLAMP, X0_CLAMP)
            if ti > 0:
                x = ab_prev.sqrt() * x0_hat + (1 - ab_prev).sqrt() * torch.randn_like(x)
            else:
                x = x0_hat
        return x

    # strict=True: this checkpoint was written by this very run, so a key
    # mismatch means the sampler would run on a partly random network.
    sd = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()
    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds)
    for batch in test_dl:
        cond, tgt = build_input(batch, grid_shape, device)
        with timed_forward(timings, device):
            pred = ddpm_sample(cond)
        records.append(evaluate_field(pred[0, :3], tgt[0, :3],
                                      mask=batch["mask"][0],
                                      norm_stats=norm_stats))

    summary = {
        "val_best_mse": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        "diffusion_steps": T,
        "schedule": schedule,
        "alpha_bar_terminal": float(alpha_bar[-1]),
        "tier": "demonstration",
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
