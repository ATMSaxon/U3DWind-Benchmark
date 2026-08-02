"""B1h: Fourier Neural Operator 3D, for the wind-field surrogate task.

Uses the neuraloperator library's FNO3d wrapper. Inputs/outputs match B1e UNet3D.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# One shared input builder for the whole task: this file used to keep a private
# closure, which is how it would have missed the scenario channels.
from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, build_input, resolve_in_channels)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)
    from neuralop.models import FNO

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
    train_dl = DataLoader(train_ds, batch_size=cfg.get("batch_size", 1), shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=1)

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    model = FNO(n_modes=tuple(cfg.get("n_modes", (16, 16, 8))),
                hidden_channels=cfg.get("hidden_channels", 32),
                in_channels=in_ch, out_channels=4,
                n_layers=cfg.get("n_layers", 4)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cfg.get("amp", True))

    first = ds_full[0]
    grid_shape = tuple(first["field"].shape[-3:])

    best_val = float("inf")
    hist = []
    epochs = int(cfg.get("epochs", 60))
    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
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
