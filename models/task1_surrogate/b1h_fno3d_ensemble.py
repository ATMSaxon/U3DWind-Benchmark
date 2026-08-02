"""B1h-Ensemble: Deep ensemble of 3 FNO3D checkpoints (Task 1 UQ variant).

Loads seed{0,1,2} FNO3D checkpoints produced by ``b1h_fno3d`` under
``runs/task1/fno3d/<split>/seedK/best.pt``. No retraining unless any checkpoint
is missing.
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

# One shared input builder for the whole task: this file used to keep a private
# closure, which is how it would have missed the scenario channels.
from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, build_input, resolve_in_channels)
from models.task1_surrogate.b1h_fno3d import train_and_evaluate as _train_single


def _ckpt_path(base_runs: Path, split: str, member: int) -> Path:
    return base_runs / f"task1/fno3d/{split}/seed{member}/best.pt"


def train_and_evaluate(cfg: dict, split: str, held_out_city: str, seed: int,
                       out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)
    from neuralop.models import FNO

    n_members = int(cfg.get("n_members", 3))
    base_runs = Path(cfg.get("base_runs", "D:/zhoushixiong/laat_benchmarks/runs"))
    base_cfg = dict(cfg.get("base_cfg", {}))
    base_cfg.setdefault("index", cfg["index"])
    base_cfg.setdefault("variables", cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke")))
    base_cfg.setdefault("n_modes", cfg.get("n_modes", (16, 16, 8)))
    base_cfg.setdefault("hidden_channels", cfg.get("hidden_channels", 32))
    base_cfg.setdefault("n_layers", cfg.get("n_layers", 4))
    base_cfg.setdefault("epochs", cfg.get("epochs", 60))
    base_cfg.setdefault("batch_size", cfg.get("batch_size", 1))
    base_cfg.setdefault("lr", cfg.get("lr", 1e-3))
    base_cfg.setdefault("amp", cfg.get("amp", False))
    base_cfg.setdefault("val_every", cfg.get("val_every", 2))
    base_cfg.setdefault("crop_z", cfg.get("crop_z", (0, 32)))
    base_cfg.setdefault("crop_xy", cfg.get("crop_xy", 384))
    # members must be built with the same conditioning as the wrapper, or a
    # checkpoint trained here would not load back into it
    base_cfg.setdefault("in_channels", cfg.get("in_channels"))

    ckpts: List[Path] = []
    trained: List[int] = []
    for m in range(n_members):
        ck = _ckpt_path(base_runs, split, m)
        if not ck.exists():
            member_out = out_dir / f"member{m}"
            member_out.mkdir(parents=True, exist_ok=True)
            print(f"[fno_ensemble] training member {m}", flush=True)
            _train_single(base_cfg, split, held_out_city, seed=m, out_dir=member_out)
            ck = member_out / "best.pt"
            trained.append(m)
        ckpts.append(ck)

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
    models = []
    for ck in ckpts:
        mm = FNO(n_modes=tuple(base_cfg["n_modes"]),
                 hidden_channels=base_cfg["hidden_channels"],
                 in_channels=in_ch, out_channels=4,
                 n_layers=base_cfg["n_layers"]).to(device)
        mm.load_state_dict(torch.load(ck, map_location=device, weights_only=False))
        mm.eval()
        models.append(mm)

    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds_full)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            with timed_forward(timings, device):
                preds = torch.stack([mm(inp) for mm in models], dim=0)
                mean_pred = preds.mean(dim=0)
            std_pred = preds.std(dim=0)
            rec = evaluate_field(mean_pred[0, :3], tgt[0, :3],
                                 mask=batch["mask"][0], norm_stats=norm_stats)
            # ensemble spread is this baseline's UQ readout, kept per case
            rec["ensemble_std"] = float(std_pred.mean().item())
            records.append(rec)

    summary = {
        "baseline": "fno3d_ensemble",
        "n_members": len(models),
        "members_trained_now": trained,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(test_ds),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
