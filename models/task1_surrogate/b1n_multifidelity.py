"""B1n: Multi-fidelity ensemble.

Loads the UNet3D and FNO3D checkpoints of the SAME campaign, runs both at
inference, then applies a learned per-voxel gating network (small 3D CNN)
trained via a tiny linear-combination head. Backbones are frozen; only gating +
mixing are trained (20 epochs).

The two members used to be loaded through ``if path.exists()`` plus
``strict=False``, and the config named ``runs/task1/...``, a run root that the
revision campaign no longer writes to. Both backbones were therefore randomly
initialised and the gate could only mix two untrained networks, which is why
this row reported a val L1 of 0.8235 against 0.26 to 0.34 for its own members.
The gate output is a convex combination, so its loss cannot exceed the worse
member: a number above both members is by itself proof that the members were
not the trained ones. Checkpoints are now derived from the run's own --out root
and loaded strictly, and the resolved paths and their mtimes travel in
summary.json so the next audit can tell which weights produced a number.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.task1_surrogate.b1e_unet3d import (
    INPUT_CHANNELS, UNet3D, build_input, resolve_in_channels)


class GateNet(nn.Module):
    """Small 3D CNN producing per-voxel, per-channel gate weights in [0, 1]."""
    def __init__(self, in_ch=12, out_ch=4, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv3d(hidden, out_ch, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def run_root(out_dir: Path) -> Path:
    """The ``--out`` root the run was launched with.

    scripts/run_benchmark.py builds ``out_dir`` as
    ``<root>/task1/<model>/<split>/seed<N>``, so the sibling baselines of the
    same campaign sit under the same root. Deriving the member paths from it is
    what keeps the gate and its members in one campaign; a literal path in the
    config silently survives a campaign change.
    """
    out_dir = Path(out_dir).resolve()
    for anc in out_dir.parents:
        if anc.name == "task1":
            return anc.parent
    raise ValueError(
        f"cannot derive the run root from {out_dir}: expected a "
        f"<root>/task1/<model>/<split>/seed<N> layout as written by "
        f"scripts/run_benchmark.py. Set unet_ckpt and fno_ckpt in the config to "
        f"name the member checkpoints explicitly.")


def member_ckpt(cfg: dict, key: str, model_dir: str, out_dir: Path, split: str,
                seed: int) -> Path:
    """Resolve one member checkpoint: config override, else same root/split/seed."""
    override = cfg.get(key)
    if override:
        return Path(override)
    return run_root(out_dir) / "task1" / model_dir / str(split) / f"seed{int(seed)}" / "best.pt"


def load_strict(model: nn.Module, ckpt_path: Path, what: str) -> Path:
    """Load ``ckpt_path`` into ``model`` or raise. Never partially loads.

    A frozen backbone that failed to load is indistinguishable at runtime from
    one that loaded, which is exactly how this baseline ran a whole revision
    campaign on random weights.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"{what} checkpoint not found at {ckpt_path}. Train it first, e.g.\n"
            f"  python scripts/run_benchmark.py --task 1 --model {what} "
            f"--split <SPLIT> --seed <SEED> --out <the same --out root>")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and isinstance(sd.get("state_dict"), dict):
        sd = sd["state_dict"]          # tolerate a wrapped training checkpoint
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"{what} checkpoint {ckpt_path} holds no state dict")
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{what} checkpoint {ckpt_path} does not match this architecture: {exc}\n"
            f"A member trained before the conditioning change (scenario one-hot) has "
            f"to be retrained; loading it partially would leave random weights in a "
            f"frozen backbone.") from exc
    return ckpt_path


def _ckpt_stamp(path: Path) -> dict:
    st = Path(path).stat()
    return {
        "path": str(path),
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
        "size_bytes": int(st.st_size),
    }


def _load_unet(ckpt_path, device, base=16, depth=3, in_ch=INPUT_CHANNELS):
    m = UNet3D(in_ch=in_ch, out_ch=4, base=base, depth=depth).to(device)
    load_strict(m, ckpt_path, "unet3d")
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def _load_fno(ckpt_path, device, n_modes=(16, 16, 8), hidden_channels=32, n_layers=4,
              in_ch=INPUT_CHANNELS):
    try:
        from neuralop.models import FNO
    except ImportError as exc:
        raise RuntimeError("neuralop required for FNO branch") from exc
    m = FNO(n_modes=tuple(n_modes), hidden_channels=hidden_channels,
            in_channels=in_ch, out_channels=4, n_layers=n_layers).to(device)
    load_strict(m, ckpt_path, "fno3d")
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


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
    in_ch = resolve_in_channels(cfg, INPUT_CHANNELS)
    unet_path = member_ckpt(cfg, "unet_ckpt", "unet3d", out_dir, split, seed)
    fno_path = member_ckpt(cfg, "fno_ckpt", "fno3d", out_dir, split, seed)
    print(f"[mf] members: unet={unet_path} fno={fno_path}", flush=True)
    unet = _load_unet(unet_path, device, base=cfg.get("unet_base", 16),
                      depth=cfg.get("unet_depth", 3), in_ch=in_ch)
    fno = _load_fno(fno_path, device,
                    n_modes=cfg.get("n_modes", (16, 16, 8)),
                    hidden_channels=cfg.get("hidden_channels", 32),
                    n_layers=cfg.get("n_layers", 4), in_ch=in_ch)
    members = {"unet3d": _ckpt_stamp(unet_path), "fno3d": _ckpt_stamp(fno_path)}

    # Gate takes (unet_pred, fno_pred, cond) -> 4 per-voxel weights
    gate = GateNet(in_ch=4 + 4 + in_ch, out_ch=4, hidden=cfg.get("gate_hidden", 16)).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-5)

    def _predict_backbones(inp):
        with torch.no_grad():
            u_pred = unet(inp)
            f_pred = fno(inp)
        return u_pred, f_pred

    best_val = float("inf"); hist = []
    # None, not zeros: with an empty validation split there is no member loss to
    # report, and a stamped 0.0 would make val_best_l1 (which then falls back to
    # the train loss) look like it beat both members, i.e. it would fake a
    # violation of the convex-combination check this pair exists for.
    member_l1: dict[str, float] | None = None
    epochs = int(cfg.get("epochs", 20))
    for ep in range(epochs):
        gate.train()
        tr = 0.0; t0 = time.time()
        for batch in train_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            u_pred, f_pred = _predict_backbones(inp)
            opt.zero_grad(set_to_none=True)
            g_in = torch.cat([u_pred, f_pred, inp], dim=1)
            w = gate(g_in)
            pred = w * u_pred + (1 - w) * f_pred
            loss = F.l1_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            tr += loss.item()
        tr /= max(1, len(train_dl))
        print(f"[mf] ep={ep} train_l1={tr:.4f} dt={time.time()-t0:.1f}s", flush=True)

        if (ep + 1) % cfg.get("val_every", 2) == 0 or ep == epochs - 1:
            gate.eval()
            with torch.no_grad():
                if len(val_dl) > 0:
                    vl = 0.0
                    mem = {"unet3d": 0.0, "fno3d": 0.0}
                    for batch in val_dl:
                        inp, tgt = build_input(batch, grid_shape, device)
                        u_pred, f_pred = _predict_backbones(inp)
                        g_in = torch.cat([u_pred, f_pred, inp], dim=1)
                        w = gate(g_in)
                        pred = w * u_pred + (1 - w) * f_pred
                        vl += F.l1_loss(pred, tgt).item()
                        mem["unet3d"] += F.l1_loss(u_pred, tgt).item()
                        mem["fno3d"] += F.l1_loss(f_pred, tgt).item()
                    vl /= len(val_dl)
                    member_l1 = {k: v / len(val_dl) for k, v in mem.items()}
                else:
                    vl = tr
            hist.append({"epoch": ep, "train_l1": tr, "val_l1": vl,
                         "val_l1_members": dict(member_l1) if member_l1 else None,
                         "val_split_empty": len(val_dl) == 0})
            # history entries are nested, so a bool here reaches no table
            if vl < best_val:
                best_val = vl
                torch.save(gate.state_dict(), out_dir / "best.pt")

    gate.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False))
    gate.eval()
    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds)
    with torch.no_grad():
        for batch in test_dl:
            inp, tgt = build_input(batch, grid_shape, device)
            # the two frozen backbones are part of this model, so they belong
            # inside the timed region; timing only the gate reported 0.35 ms
            # for a UNet plus an FNO plus a gate
            with timed_forward(timings, device):
                u_pred, f_pred = _predict_backbones(inp)
                g_in = torch.cat([u_pred, f_pred, inp], dim=1)
                w = gate(g_in)
                pred = w * u_pred + (1 - w) * f_pred
            records.append(evaluate_field(pred[0, :3], tgt[0, :3],
                                          mask=batch["mask"][0],
                                          norm_stats=norm_stats))

    summary = {
        "val_best_l1": best_val,
        # A convex combination cannot beat neither member nor lose to both, so
        # these two numbers are the sanity check on the gate: val_best_l1 has to
        # sit between them. With an empty validation split both the members and
        # val_best_l1 are unmeasured (val_best_l1 falls back to the train loss),
        # so the pair is stamped as null and the check does not apply.
        "val_l1_members": member_l1,
        # dict, not a bare bool: scripts/aggregate_tables.py promotes every
        # scalar summary key to a metric column, and in python a bool is a
        # scalar
        "val_protocol": {
            "split_empty": len(val_dl) == 0,
            "val_best_l1_is_train_loss": len(val_dl) == 0,
            "n_val": len(splits["val"]),
        },
        "member_checkpoints": members,
        "conditioning": {"in_channels": in_ch, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device=device),
        "n_test": len(splits["test"]),
        "history": hist,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
