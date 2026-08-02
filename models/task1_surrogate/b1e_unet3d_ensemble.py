"""B1e-Ensemble: Deep ensemble of 5 UNet3D checkpoints (Task 1 UQ variant).

Loads seed{0..4} checkpoints from ``runs/task1/unet3d/<split>/seedK/best.pt`` if
available (default path scheme). If fewer than the desired number of members
exist, trains the missing ones in-place. At inference we run every member on
the test set, average the predictions, and estimate uncertainty from the
ensemble std (mean over voxels).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, UNet3D, build_input, resolve_in_channels,
    train_and_evaluate as _train_single)


def _ckpt_path(base_runs: Path, split: str, member: int) -> Path:
    return base_runs / f"task1/unet3d/{split}/seed{member}/best.pt"


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)

    n_members = int(cfg.get("n_members", 5))
    base_runs = Path(cfg.get("base_runs", "D:/zhoushixiong/laat_benchmarks/runs"))
    base_cfg = dict(cfg.get("base_cfg", {}))
    # inherit default UNet3D training knobs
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

    # locate existing checkpoints + train missing ones
    ckpts: List[Path] = []
    trained: List[int] = []
    for m in range(n_members):
        ck = _ckpt_path(base_runs, split, m)
        if not ck.exists():
            member_out = out_dir / f"member{m}"
            member_out.mkdir(parents=True, exist_ok=True)
            print(f"[ensemble] training member {m} (no checkpoint at {ck})", flush=True)
            _train_single(base_cfg, split, held_out_city, seed=m, out_dir=member_out)
            ck = member_out / "best.pt"
            trained.append(m)
        ckpts.append(ck)
    print(f"[ensemble] using {len(ckpts)} checkpoints; newly trained={trained}", flush=True)

    # build dataset / test split (use current seed for reproducible test split)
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

    # load each member
    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    models = []
    for ck in ckpts:
        m = UNet3D(in_ch=in_ch, out_ch=4, base=base_cfg["base"], depth=base_cfg["depth"]).to(device)
        m.load_state_dict(torch.load(ck, map_location=device, weights_only=False))
        m.eval()
        models.append(m)

    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds_full)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                preds = torch.stack([mm(inp) for mm in models], dim=0)  # (M, 1, 4, Z, Y, X)
                mean_pred = preds.mean(dim=0)
            std_pred = preds.std(dim=0)
            rec = evaluate_field(mean_pred[0, :3], tgt[0, :3],
                                 mask=batch["mask"][0], norm_stats=norm_stats)
            # ensemble spread is this baseline's UQ readout, kept per case
            rec["ensemble_std"] = float(std_pred.mean().item())
            records.append(rec)

    summary = {
        "baseline": "unet3d_ensemble",
        "n_members": len(models),
        "members_trained_now": trained,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(test_ds),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
