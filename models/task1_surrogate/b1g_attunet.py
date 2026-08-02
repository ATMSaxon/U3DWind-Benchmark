"""B1g: Attention UNet 3D for wind-field surrogate.

Implements the attention-gated skip connections from Oktay et al. 2018 adapted
for 3D. Same CLI contract as B1e.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# One shared input builder for the whole task: this file used to keep a
# byte-identical copy, which is how it would have missed the scenario channels.
from models.task1_surrogate.b1e_unet3d import (  # noqa: F401  (re-exported)
    INPUT_CHANNELS, build_input, resolve_in_channels)


def block(ci, co, gn=8):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1, bias=False),
        nn.GroupNorm(min(gn, co), co), nn.SiLU(inplace=True),
        nn.Conv3d(co, co, 3, padding=1, bias=False),
        nn.GroupNorm(min(gn, co), co), nn.SiLU(inplace=True),
    )


class AttentionGate3D(nn.Module):
    def __init__(self, in_skip: int, in_gate: int, inter: int):
        super().__init__()
        self.wg = nn.Conv3d(in_gate, inter, 1)
        self.wx = nn.Conv3d(in_skip, inter, 1)
        self.psi = nn.Conv3d(inter, 1, 1)

    def forward(self, x_skip, g):
        if g.shape[-3:] != x_skip.shape[-3:]:
            g = F.interpolate(g, size=x_skip.shape[-3:], mode="trilinear", align_corners=False)
        a = torch.sigmoid(self.psi(F.silu(self.wx(x_skip) + self.wg(g))))
        return x_skip * a


class AttentionUNet3D(nn.Module):
    def __init__(self, in_ch=4, out_ch=4, base=16, depth=3):
        super().__init__()
        self.depth = depth
        chans = [base * (2 ** i) for i in range(depth + 1)]
        self.inc = block(in_ch, chans[0])
        self.downs = nn.ModuleList([block(chans[i], chans[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool3d(2)
        self.ups = nn.ModuleList([
            nn.ConvTranspose3d(chans[i + 1], chans[i], 2, stride=2)
            for i in range(depth - 1, -1, -1)
        ])
        self.gates = nn.ModuleList([
            AttentionGate3D(chans[i], chans[i + 1], chans[i])
            for i in range(depth - 1, -1, -1)
        ])
        self.up_blocks = nn.ModuleList([block(chans[i + 1], chans[i]) for i in range(depth - 1, -1, -1)])
        self.outc = nn.Conv3d(chans[0], out_ch, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for i in range(self.depth):
            skips.append(self.downs[i](self.pool(skips[-1])))
        h = skips[-1]
        for k in range(self.depth):
            skip = skips[self.depth - 1 - k]
            skip_gated = self.gates[k](skip, h)
            up = self.ups[k](h)
            if up.shape[-3:] != skip_gated.shape[-3:]:
                dz = skip_gated.shape[-3] - up.shape[-3]
                dy = skip_gated.shape[-2] - up.shape[-2]
                dx = skip_gated.shape[-1] - up.shape[-1]
                up = F.pad(up, (0, dx, 0, dy, 0, dz))
            h = self.up_blocks[k](torch.cat([skip_gated, up], dim=1))
        return self.outc(h)


def train_and_evaluate(cfg, split, held_out_city, seed, out_dir):
    torch.manual_seed(seed); np.random.seed(seed)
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

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = AttentionUNet3D(in_ch=in_ch, out_ch=4,
                            base=cfg.get("base", 16),
                            depth=cfg.get("depth", 3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.get("amp", True))

    first = ds_full[0]
    grid_shape = tuple(first["field"].shape[-3:])
    print(f"[attunet] n_train={len(train_ds)} n_val={len(val_ds)} n_test={len(test_ds)}", flush=True)

    best_val = float("inf")
    hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        ep_t0 = time.time()
        for batch in train_dl:
            inp, tgt = build_input(batch, grid_shape, device)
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
        print(f"[attunet] ep={ep} train_l1={tr_loss:.4f} dt={ep_dt:.1f}s", flush=True)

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
                    vl = tr_loss
            hist.append({"epoch": ep, "train_l1": tr_loss, "val_l1": vl})
            if vl < best_val:
                best_val = vl
                torch.save(model.state_dict(), out_dir / "best.pt")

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
        "val_best_l1": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(test_ds),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
