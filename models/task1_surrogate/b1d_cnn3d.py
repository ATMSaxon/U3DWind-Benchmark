"""B1d: Plain 3D-CNN encoder-decoder (no skip connections).

Shows the gain from UNet's skip connections by ablation. Same CLI contract as B1e.
"""
from __future__ import annotations

import json, time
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
    )


class CNN3D(nn.Module):
    def __init__(self, in_ch=4, out_ch=4, base=16, depth=3):
        super().__init__()
        chans = [base * (2 ** i) for i in range(depth + 1)]
        enc = [block(in_ch, chans[0])]
        for i in range(depth):
            enc.append(nn.MaxPool3d(2))
            enc.append(block(chans[i], chans[i + 1]))
        dec = []
        for i in range(depth - 1, -1, -1):
            dec.append(nn.ConvTranspose3d(chans[i + 1], chans[i], 2, stride=2))
            dec.append(block(chans[i], chans[i]))
        self.enc = nn.Sequential(*enc)
        self.dec = nn.Sequential(*dec)
        self.outc = nn.Conv3d(chans[0], out_ch, 1)

    def forward(self, x):
        h = self.enc(x)
        h = self.dec(h)
        # align spatial dims if rounding lost them
        return self.outc(h)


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

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = CNN3D(in_ch=in_ch, out_ch=4, base=cfg.get("base", 16), depth=cfg.get("depth", 3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.get("amp", True))

    grid_shape = tuple(ds[0]["field"].shape[-3:])
    best_val = float("inf")
    hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr = 0.0; t0 = time.time()
        for batch in train_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=cfg.get("amp", True)):
                pred = model(inp)
                # resize pred to tgt spatial shape if rounding lost cells
                if pred.shape[-3:] != tgt.shape[-3:]:
                    pred = F.interpolate(pred, size=tgt.shape[-3:], mode="trilinear", align_corners=False)
                loss = F.l1_loss(pred, tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr += loss.item()
        tr /= max(1, len(train_dl))
        print(f"[cnn3d] ep={ep} train_l1={tr:.4f} dt={time.time()-t0:.1f}s", flush=True)

        if (ep + 1) % cfg.get("val_every", 2) == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                if len(val_dl) > 0:
                    vl = 0.0
                    for batch in val_dl:
                        inp, tgt = build_input(batch, grid_shape, device)
                        pred = model(inp)
                        if pred.shape[-3:] != tgt.shape[-3:]:
                            pred = F.interpolate(pred, size=tgt.shape[-3:], mode="trilinear", align_corners=False)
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
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                pred = model(inp)
                if pred.shape[-3:] != tgt.shape[-3:]:
                    pred = F.interpolate(pred, size=tgt.shape[-3:], mode="trilinear", align_corners=False)
            records.append(evaluate_field(pred[0, :3], tgt[0, :3],
                                          mask=batch["mask"][0],
                                          norm_stats=norm_stats))

    summary = {
        "val_best_l1": best_val,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
