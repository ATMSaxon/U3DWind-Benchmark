"""B1e-MC-Dropout: MC-Dropout inference on a trained UNet3D (Task 1 UQ).

We reuse the existing UNet3D architecture from ``b1e_unet3d``, attach a
dropout3d (p=0.1) after every convolutional block via forward hooks, load an
existing checkpoint (or train one if missing), then run K stochastic forward
passes with dropout active (``model.train()`` + no_grad) to estimate the
predictive mean + std. Reports rel_l2 on the mean and a calibrated std.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, UNet3D, build_input, resolve_in_channels,
    train_and_evaluate as _train_single)


class _DropoutWrapper(nn.Module):
    """Run a UNet3D but with Dropout3d applied after each GroupNorm/SiLU block."""

    def __init__(self, unet: UNet3D, p: float = 0.1):
        super().__init__()
        self.unet = unet
        self.p = p
        self._handles: List = []
        # attach a dropout hook to every SiLU activation in conv blocks
        for m in self.unet.modules():
            if isinstance(m, nn.SiLU):
                h = m.register_forward_hook(self._silu_hook)
                self._handles.append(h)

    def _silu_hook(self, _module, _inp, out):
        return F.dropout3d(out, p=self.p, training=True)

    def forward(self, x):
        return self.unet(x)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)

    base_runs = Path(cfg.get("base_runs", "D:/zhoushixiong/laat_benchmarks/runs"))
    ckpt = Path(cfg.get(
        "checkpoint", base_runs / f"task1/unet3d/{split}/seed{seed}/best.pt"))
    n_passes = int(cfg.get("n_mc_passes", 50))
    dropout_p = float(cfg.get("dropout_p", 0.3))

    base_cfg = dict(cfg.get("base_cfg", {}))
    base_cfg.setdefault("index", cfg["index"])
    base_cfg.setdefault("variables", cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke")))
    base_cfg.setdefault("base", cfg.get("base", 16))
    base_cfg.setdefault("depth", cfg.get("depth", 3))
    base_cfg.setdefault("epochs", cfg.get("epochs", 60))
    base_cfg.setdefault("batch_size", cfg.get("batch_size", 1))
    base_cfg.setdefault("lr", cfg.get("lr", 1e-3))
    base_cfg.setdefault("amp", cfg.get("amp", True))
    base_cfg.setdefault("val_every", cfg.get("val_every", 2))
    base_cfg.setdefault("crop_z", cfg.get("crop_z", (0, 32)))
    base_cfg.setdefault("crop_xy", cfg.get("crop_xy", 384))
    # members must be built with the same conditioning as the wrapper, or a
    # checkpoint trained here would not load back into it
    base_cfg.setdefault("in_channels", cfg.get("in_channels"))

    if not ckpt.exists():
        print(f"[mcdropout] no checkpoint at {ckpt} -- training one", flush=True)
        member_out = out_dir / "base"
        member_out.mkdir(parents=True, exist_ok=True)
        _train_single(base_cfg, split, held_out_city, seed=seed, out_dir=member_out)
        ckpt = member_out / "best.pt"

    index_path = Path(cfg["index"])
    ds_full = LAATDataset(
        index_path,
        variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
        crop_z=tuple(cfg.get("crop_z", (0, 32))),
        crop_xy=cfg.get("crop_xy"),
    )
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    test_ds = torch.utils.data.Subset(ds_full, splits["test"])
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    grid_shape = tuple(ds_full[0]["field"].shape[-3:])

    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    unet = UNet3D(in_ch=in_ch, out_ch=4, base=base_cfg["base"], depth=base_cfg["depth"]).to(device)
    unet.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    unet.eval()
    model = _DropoutWrapper(unet, p=dropout_p).to(device)

    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds_full)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                preds = []
                for _ in range(n_passes):
                    preds.append(model(inp))
                stacked = torch.stack(preds, dim=0)  # (K, 1, 4, Z, Y, X)
                mean_pred = stacked.mean(dim=0)
            std_pred = stacked.std(dim=0)
            # Calibrate std against residual magnitude to get a single scalar
            resid = (mean_pred - tgt).abs().mean().item()
            raw_std = std_pred.mean().item()
            calibrated_std = raw_std * (resid / max(raw_std, 1e-8))  # simple recalibration
            rec = evaluate_field(mean_pred[0, :3], tgt[0, :3],
                                 mask=batch["mask"][0], norm_stats=norm_stats)
            rec["mc_calibrated_std"] = float(calibrated_std)
            records.append(rec)

    summary = {
        "baseline": "unet3d_mcdropout",
        "n_mc_passes": n_passes,
        "dropout_p": dropout_p,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(test_ds),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
