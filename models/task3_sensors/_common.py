"""Shared helpers for Task 3 sensor-reconstruction baselines.

The track was numbered 5 in an earlier draft, so the helper and dataset names
kept the 5 (``load_task5``, ``Task5Dataset``); the paper-facing number is 3.

Every Task 3 baseline imports from here to avoid copy-pasted boilerplate.

    - ``load_task5``:          build the dataset and split indices
    - ``eval_case``:           compute rel-L2 + slab-MAE + spectrum error on
                                one predicted/ground-truth field
    - ``sensor_efficiency``:   sweep n_s in {16, 64, 256} and return dict
    - ``maybe_sensor_efficiency``: sweep only when the protocol allows it
    - ``save_summary``:        write ``summary.json`` and return dict
    - ``to_grid_scatter``:     voxel-scatter sensor values into a (3, Z, Y, X)
                                array, with accompanying mask channel
    - ``masked_field_loss``:   MAE restricted to fluid cells
    - ``AMPContext``:          small helper to toggle AMP cleanly

Metric convention (T3-05/T3-09). There is exactly one rel-L2 and one slab-MAE
in this task and both are restricted to fluid cells. Predictions are masked
centrally in ``apply_fluid_mask`` rather than by each baseline, because six
baselines used to mask themselves and the rest did not, which put the two
families on different metrics in the sweep table. The unmasked slab MAE is
still emitted, under the explicit name ``slab_mae_unmasked``.

Sweep convention (T3-04/T3-08). Both sweep axes are like-for-like or absent.
On the n_s axis a learned model is either retrained with n_s randomised over
the tiers or excluded with a note. On the strategy axis the per-strategy
breakdown is emitted for training-free families only; a learned model appears
under its own training strategy and the other strategies are listed in
``sensor_efficiency_protocol.strategy_exclusions``. Curve entries name the
requested tier ``n_s_requested`` and the realised count
``n_s_effective_mean``, matching the dataset sample's ``n_s_requested`` /
``n_s``.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from data.task3_dataset import Task5Dataset, split_indices
from data.task3_sensors import (
    DEFAULT_SIGMA_OBS, DEFAULT_STRATEGY, N_S_TIERS, SENSOR_STRATEGIES,
    SLAB_Z_M, slab_indices,
)
from metrics.field_metrics import rel_l2, mae_slab, spectrum_log_l2


SENSOR_SWEEP = N_S_TIERS


def load_task5(cfg: dict, split: str, held_out_city: str, seed: int,
               n_sensors: int | None = None) -> tuple[Task5Dataset, dict]:
    manifest = Path(cfg["manifest"])
    if not manifest.is_absolute():
        _root = str(cfg.get("cache_root") or os.environ.get("LAAT_CACHE_ROOT", "") or "")
        if _root:
            manifest = Path(_root) / manifest
    ds = Task5Dataset(
        manifest,
        n_sensors=int(n_sensors or cfg.get("n_sensors", 64)),
        sensor_strategy=str(cfg.get("sensor_strategy", "mixed")),
        seed=seed,
        # One observation-noise level for the whole task. The Kalman
        # likelihood assumes exactly this sigma, so the generator and the
        # assimilation baseline have to read the same number.
        sigma_obs=float(cfg.get("obs_noise_sigma", DEFAULT_SIGMA_OBS)),
    )
    splits = split_indices(ds, split=split, held_out_city=held_out_city, seed=seed)
    return ds, splits


# ---- metrics --------------------------------------------------------------

def fluid_mask(fluid: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor | None:
    """(Z, Y, X) float mask, 1 on fluid cells, or None when no fluid given."""
    if fluid is None:
        return None
    return (fluid > 0.5).to(like)


def apply_fluid_mask(pred: torch.Tensor,
                     fluid: torch.Tensor | None) -> torch.Tensor:
    """Zero a prediction inside solid cells.

    Applied once, centrally, to every family. Doing it inside individual
    baselines is what made the classical family's rel-L2 masked and the deep
    family's unmasked in the same table.
    """
    m = fluid_mask(fluid, pred)
    if m is None:
        return pred
    return pred * m


def masked_rel_l2(pred: torch.Tensor, target: torch.Tensor,
                  fluid: torch.Tensor | None = None) -> float:
    """The single rel-L2 definition used by this task: solids excluded."""
    solid = None if fluid is None else (fluid < 0.5).to(pred)
    return float(rel_l2(pred, target, mask=solid))


def masked_mae_slab(pred: torch.Tensor, target: torch.Tensor,
                    z0: int, z1: int,
                    fluid: torch.Tensor | None = None) -> float:
    """Slab MAE over fluid voxels only.

    The unmasked mean divided by the whole slab volume, including the solid
    voxels where both fields are exactly zero, so it read lower for cases with
    more building volume and was not comparable across cases or cities.

    Delegates to ``metrics.field_metrics.mae_slab`` so Tasks 1 and 3 share one
    implementation; that module's ``mask`` is the SOLID mask, this one takes
    the fluid field the Task 3 samples carry.
    """
    solid = None if fluid is None else (fluid < 0.5).to(pred)
    return float(mae_slab(pred, target, z0, z1, mask=solid))


def eval_case(pred: torch.Tensor, target: torch.Tensor,
              fluid: torch.Tensor | None = None,
              z_coords: torch.Tensor | None = None,
              dz: float = 1.0) -> dict:
    """pred, target: (3, Z, Y, X). fluid: (Z, Y, X), 1 fluid 0 solid.

    The slab band is the manuscript's UAM-critical 50-200 m window, derived
    from the real lattice altitudes; the old fixed ``z in [1, 8)`` window was
    an index range that, on the 40 m v2 lattice, ran from 55 m to 296 m.
    """
    Z = pred.shape[-3]
    zc = None if z_coords is None else np.asarray(z_coords.detach().cpu()
                                                  if torch.is_tensor(z_coords)
                                                  else z_coords, dtype=np.float64)
    z0, z1 = slab_indices(zc, float(dz), int(Z), SLAB_Z_M)
    pred_m = apply_fluid_mask(pred, fluid)
    target_m = apply_fluid_mask(target, fluid)
    solid = None if fluid is None else (fluid < 0.5).to(pred)
    return {
        "rel_l2":      masked_rel_l2(pred_m, target_m, fluid),
        "slab_mae":    masked_mae_slab(pred_m, target_m, z0, z1, fluid),
        "slab_mae_unmasked": float(mae_slab(pred_m, target_m, z0, z1)),
        "slab_z_idx":  [int(z0), int(z1)],
        # The whole (3, Z, Y, X) block, not ``[0]``: horizontal_spectrum sums
        # power over the three velocity channels, so this is the kinetic-energy
        # spectrum. Task 1 scores eps_E the same way, and the Discussion puts
        # the two columns side by side, so a u-only spectrum here would give
        # one symbol two meanings.
        "spectrum_err": float(spectrum_log_l2(pred_m, target_m, mask=solid)),
    }


def eval_sample(pred: torch.Tensor, sample: dict) -> dict:
    """``eval_case`` against the ground truth carried by a dataset sample."""
    return eval_case(pred, sample["field"].float(),
                     fluid=sample["fluid"].float(),
                     z_coords=sample.get("z_coords"),
                     dz=float(sample.get("dz", 1.0)))


# ---- sensor-efficiency sweep ---------------------------------------------

def sweep_protocol(cfg: dict, trained: bool) -> dict:
    """Decide whether this baseline may be swept over n_s, and record how.

    A model trained once at n_s = 64 and then scored at n_s = 16 and 256 is
    measuring out-of-distribution generalisation to an unseen sensor count,
    not sensor efficiency. Such a run is either retrained across the tiers
    (``train_n_s_sweep: true``, the cheap option) or excluded from the sweep
    with a note, never silently reported next to families that have no
    training-time n_s at all.

    The strategy axis carries the same hazard and is resolved the same way,
    but without the retraining escape hatch. A learned model is trained on one
    network topology (``sensor_strategy``); scoring it on a rooftop-only or
    corridor-only network it never saw and tabulating that next to a ROM
    family which has no training-time strategy at all is the n_s confound on a
    second axis. So the per-strategy breakdown is produced for training-free
    families only: a learned baseline is reported under its training strategy
    and the remaining strategies land in ``strategy_exclusions``, with a note,
    instead of being silently evaluated.
    """
    tiers = tuple(int(v) for v in cfg.get("sweep_n_values", SENSOR_SWEEP))
    requested = tuple(str(s) for s in cfg.get("sweep_strategies", ())) or None
    if requested is not None:
        bad = [s for s in requested if s not in SENSOR_STRATEGIES]
        if bad:
            raise ValueError(f"unknown sweep strategies {bad}")
    train_n_s = int(cfg.get("n_sensors", 64))
    train_strategy = str(cfg.get("sensor_strategy", DEFAULT_STRATEGY))
    strategies = requested
    strategy_exclusions: list[str] = []
    if trained and requested is not None:
        strategy_exclusions = [s for s in requested if s != train_strategy]
        strategies = (train_strategy,)
    base = {"n_values": list(tiers), "strategies": list(strategies) if strategies
            else None,
            "strategies_requested": list(requested) if requested else None,
            "strategy_exclusions": strategy_exclusions,
            "excluded": False, "off_design": False}
    if strategy_exclusions:
        base["strategy_exclusion_note"] = (
            f"per-strategy breakdown restricted to the training strategy "
            f"{train_strategy!r}: {strategy_exclusions} would score a model "
            f"trained on the {train_strategy!r} network against networks it "
            f"never saw, which is not comparable with the training-free "
            f"families that carry the same breakdown. Train one model per "
            f"strategy if those columns are wanted.")
    if not trained:
        return {**base, "protocol": "no-training",
                "train_n_s": None, "train_strategy": None}
    base["train_strategy"] = train_strategy
    if bool(cfg.get("train_n_s_sweep", False)):
        return {**base, "protocol": "trained with n_s randomised over the tiers",
                "train_n_s": "sweep"}
    if bool(cfg.get("allow_off_design_sweep", False)):
        return {**base, "off_design": True,
                "protocol": f"trained once at n_s={train_n_s}, evaluated off-design",
                "train_n_s": train_n_s}
    return {**base, "excluded": True, "train_n_s": train_n_s,
            "protocol": f"trained once at n_s={train_n_s}",
            "exclusion_note": (
                f"excluded from the sensor-efficiency sweep: the model was "
                f"trained at a single n_s={train_n_s} and would be evaluated "
                f"off-design at the other tiers. Set train_n_s_sweep: true to "
                f"retrain across tiers, or allow_off_design_sweep: true to "
                f"report it as an explicit off-design measurement.")}


def enable_train_n_s_tiers(ds: Task5Dataset, protocol: dict,
                           batch_size: int = 1) -> None:
    """Switch on per-sample n_s randomisation when the protocol asks for it.

    Samples drawn at different n_s have different sensor-tensor shapes and the
    default collate cannot stack them, so a batch larger than one fails inside
    the DataLoader after the run has already paid for the POD/pool setup. Fail
    at launch instead.
    """
    if protocol.get("train_n_s") != "sweep":
        return
    if int(batch_size) != 1:
        raise ValueError(
            f"train_n_s_sweep needs batch_size 1, got {batch_size}: samples "
            f"drawn at different n_s cannot be collated into one batch")
    ds.set_train_n_s_tiers(protocol["n_values"])


def sensor_efficiency(ds: Task5Dataset, test_ids: list[int],
                      predict_fn: Callable[[dict], torch.Tensor],
                      n_values: Sequence[int] = SENSOR_SWEEP,
                      strategies: Sequence[str] | None = None,
                      protocol: dict | None = None) -> dict:
    """Take the n_s prefix of the pool for each (n_s, strategy), call
    predict_fn per sample, aggregate rel-L2.

    ``predict_fn`` receives the Task5Dataset sample dict and returns a
    (3, Z, Y, X) tensor. The canonical sweep is ``n_s in {16, 64, 256}``;
    if ``strategies`` is None we report only the dataset's currently
    configured strategy. Pass e.g. ``("rooftop", "corridor", "mixed")`` to
    do the full per-strategy breakdown; the primary (configured) strategy is
    always also emitted under the bare ``str(n_s)`` key so the sweep table
    keys do not change shape when a breakdown is requested.

    Which strategies are legitimate for a given baseline is ``sweep_protocol``'s
    call, not this function's: a learned model is handed only its training
    strategy, so every entry produced here is on-design on both axes.

    rel-L2 here is the same masked definition ``eval_case`` reports, so the
    n_s = 64 column of the sweep equals the headline table.
    """
    original_n = ds.n_sensors
    original_strategy = ds.sensor_strategy
    original_tiers = getattr(ds, "train_n_s_tiers", None)
    primary = original_strategy
    if strategies is None:
        strategies = (primary,)
    strategies = tuple(dict.fromkeys(str(s) for s in strategies))
    curve: dict = {}
    try:
        # Evaluation is never randomised, whatever the training protocol was.
        if hasattr(ds, "set_train_n_s_tiers"):
            ds.set_train_n_s_tiers(None)
        for strategy in strategies:
            ds.set_sensor_strategy(strategy)
            for n in n_values:
                ds.set_n_sensors(int(n))
                errs, n_roof, n_corr, n_eff = [], [], [], []
                for i in test_ids:
                    sample = ds[i]
                    pred = predict_fn(sample).detach().cpu().float()
                    tgt = sample["field"].float()
                    fluid = sample["fluid"].float()
                    pred = apply_fluid_mask(pred, fluid)
                    errs.append(masked_rel_l2(pred, apply_fluid_mask(tgt, fluid),
                                              fluid))
                    n_roof.append(int(sample.get("n_rooftop", 0)))
                    n_corr.append(int(sample.get("n_corridor", 0)))
                    n_eff.append(int(sample.get("n_s", n)))
                entry = {
                    "rel_l2_mean": float(np.mean(errs)) if errs else float("nan"),
                    "rel_l2_std":  float(np.std(errs)) if errs else float("nan"),
                    # The sweep tier that was asked for, never the realised
                    # count. Both dicts that reach summary.json now agree:
                    # n_s_requested is the tier, n_s(_effective) is what the
                    # network actually held.
                    "n_s_requested": int(n),
                    # A single-class strategy can run out of candidates before
                    # the tier is reached; then the point is not really at n_s
                    # and the table must be able to say so.
                    "n_s_effective_mean": float(np.mean(n_eff)) if n_eff else 0.0,
                    "strategy": strategy,
                    "n_rooftop_mean": float(np.mean(n_roof)) if n_roof else 0.0,
                    "n_corridor_mean": float(np.mean(n_corr)) if n_corr else 0.0,
                }
                if protocol is not None:
                    entry["train_n_s"] = protocol.get("train_n_s")
                    entry["off_design"] = bool(protocol.get("off_design", False))
                    train_strategy = protocol.get("train_strategy")
                    entry["train_strategy"] = train_strategy
                    entry["off_design_strategy"] = bool(
                        train_strategy is not None and train_strategy != strategy)
                curve[f"{strategy}_{n}"] = entry
                if strategy == primary:
                    curve[str(int(n))] = dict(entry)
    finally:
        ds.set_n_sensors(original_n)
        ds.set_sensor_strategy(original_strategy)
        if hasattr(ds, "set_train_n_s_tiers"):
            ds.set_train_n_s_tiers(original_tiers)
    return curve


def maybe_sensor_efficiency(ds: Task5Dataset, test_ids: list[int],
                            predict_fn: Callable[[dict], torch.Tensor],
                            cfg: dict, trained: bool) -> tuple[dict, dict]:
    """Sweep under the protocol ``cfg`` declares. Returns (curve, protocol);
    the curve is empty when the protocol excludes this baseline."""
    proto = sweep_protocol(cfg, trained)
    if proto["excluded"]:
        return {}, proto
    curve = sensor_efficiency(ds, test_ids, predict_fn,
                              n_values=proto["n_values"],
                              strategies=proto["strategies"],
                              protocol=proto)
    return curve, proto


def sweep_summary_fields(ds: Task5Dataset, curve: dict, protocol: dict) -> dict:
    """The three provenance blocks every Task 3 summary.json must carry."""
    out = {"sensor_efficiency": curve,
           "sensor_efficiency_protocol": protocol,
           "sensor_pool": ds.provenance() if hasattr(ds, "provenance") else {}}
    return out


def query_axes(sample: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(zs, ys, xs) query-grid axes in metres, in the sensor-position frame.

    Sensor positions are read off the real lattice, so a query grid built as
    ``arange(Z) * dz`` sits a constant z0 (~15 m on the v2 corpus) below the
    sensors it is interpolating from. Horizontal axes are referenced to the
    domain origin, exactly as ``_positions_m`` does.
    """
    Z, Y, X = sample["field"].shape[-3:]
    dx = float(sample["dx"]); dz = float(sample["dz"])

    def _axis(key: str, n: int, d: float, absolute: bool) -> np.ndarray:
        v = sample.get(key)
        if v is None:
            return (np.arange(n, dtype=np.float64) + (0.5 if absolute else 0.0)) * d
        a = np.asarray(v.detach().cpu() if torch.is_tensor(v) else v,
                       dtype=np.float64).reshape(-1)[:n]
        return a if absolute else a - a[0]

    zs = _axis("z_coords", int(Z), dz, True)
    ys = _axis("y_coords", int(Y), dx, False)
    xs = _axis("x_coords", int(X), dx, False)
    return zs.astype(np.float32), ys.astype(np.float32), xs.astype(np.float32)


def normalised_positions(pos: torch.Tensor, batch: dict) -> torch.Tensor:
    """Map (B, N, 3) metric (x, y, z) positions into [0, 1] per axis.

    Uses the real coordinate extents so the vertical offset of the first
    lattice level does not push normalised altitudes above 1.
    """
    def _rng(key: str, n_fallback: torch.Tensor, d_key: str) -> tuple[torch.Tensor, torch.Tensor]:
        v = batch.get(key)
        if torch.is_tensor(v) and v.dim() == 2:
            lo = v[:, 0].to(pos)
            hi = v[:, -1].to(pos)
            return lo, (hi - lo)
        d = batch[d_key]
        d = d.to(pos) if torch.is_tensor(d) else torch.tensor(
            [float(x) for x in d], device=pos.device, dtype=pos.dtype)
        return torch.zeros_like(d), n_fallback.to(pos) * d

    B = pos.shape[0]
    dev = pos.device
    Z, Y, X = batch["field"].shape[-3:]
    z_lo, z_ext = _rng("z_coords", torch.full((B,), float(Z - 1), device=dev), "dz")
    y_lo, y_ext = _rng("y_coords", torch.full((B,), float(Y - 1), device=dev), "dx")
    x_lo, x_ext = _rng("x_coords", torch.full((B,), float(X - 1), device=dev), "dx")
    # Sensor x/y are already relative to the domain origin; only z is absolute.
    lo = torch.stack([torch.zeros_like(x_lo), torch.zeros_like(y_lo), z_lo], dim=-1)
    ext = torch.stack([x_ext, y_ext, z_ext], dim=-1).clamp_min(1e-3)
    return (pos - lo.unsqueeze(1)) / ext.unsqueeze(1)


def to_grid_scatter(sample: dict) -> torch.Tensor:
    """Scatter sensor values into a (3, Z, Y, X) tensor, zero elsewhere."""
    Z, Y, X = sample["field"].shape[-3:]
    grid = torch.zeros((3, Z, Y, X), dtype=torch.float32)
    idx = sample["sensor_grid_idx"]
    vals = sample["sensor_vals"]
    iz, iy, ix = idx[:, 0], idx[:, 1], idx[:, 2]
    for c in range(3):
        grid[c, iz, iy, ix] = vals[:, c]
    return grid


def coarse_scatter(sample: dict, coarse_shape: tuple[int, int, int]
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter sensor values + mask directly into a coarse (Cz, Cy, Cx) grid.

    Avoids the full-res (3, 32, 831, 954) intermediate used by ``to_grid_scatter``
    which is ~380 MB per sample and is what OOMs the large DL baselines on
    24 GB GPUs.

    Returns
    -------
    scatter : (3, Cz, Cy, Cx) float32 - sensor values accumulated at nearest
              coarse voxel (averaged when multiple sensors collide).
    mask    : (1, Cz, Cy, Cx) float32 - 1 at coarse voxels that received
              at least one sensor, 0 elsewhere.
    """
    Z, Y, X = sample["field"].shape[-3:]
    Cz, Cy, Cx = [int(v) for v in coarse_shape]
    Cz = min(Cz, Z); Cy = min(Cy, Y); Cx = min(Cx, X)
    idx = sample["sensor_grid_idx"]
    vals = sample["sensor_vals"].float()
    iz = (idx[:, 0].float() * (Cz / max(Z, 1))).long().clamp_max(Cz - 1)
    iy = (idx[:, 1].float() * (Cy / max(Y, 1))).long().clamp_max(Cy - 1)
    ix = (idx[:, 2].float() * (Cx / max(X, 1))).long().clamp_max(Cx - 1)
    scatter = torch.zeros((3, Cz, Cy, Cx), dtype=torch.float32)
    count = torch.zeros((Cz, Cy, Cx), dtype=torch.float32)
    flat = iz * (Cy * Cx) + iy * Cx + ix
    for c in range(3):
        scatter[c].view(-1).index_add_(0, flat, vals[:, c])
    count.view(-1).index_add_(0, flat, torch.ones_like(vals[:, 0]))
    nz = count.clamp_min(1.0)
    scatter = scatter / nz.unsqueeze(0)
    mask = (count > 0).float().unsqueeze(0)
    return scatter, mask


def coarse_target(field: torch.Tensor, fluid: torch.Tensor,
                  coarse_shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample (B, 3, Z, Y, X) field and (B, Z, Y, X) fluid to a coarse grid.

    Field uses trilinear interp; fluid uses average-pool-style nearest so the
    mask remains binary-ish (thresholded at 0.5)."""
    B, _, Z, Y, X = field.shape
    Cz, Cy, Cx = [int(v) for v in coarse_shape]
    Cz = min(Cz, Z); Cy = min(Cy, Y); Cx = min(Cx, X)
    f_c = F.interpolate(field, size=(Cz, Cy, Cx), mode="trilinear", align_corners=False)
    fl_c = F.interpolate(fluid.unsqueeze(1), size=(Cz, Cy, Cx),
                         mode="trilinear", align_corners=False).squeeze(1)
    fl_c = (fl_c > 0.5).float()
    return f_c, fl_c


def masked_field_loss(pred: torch.Tensor, target: torch.Tensor,
                      fluid: torch.Tensor | None = None) -> torch.Tensor:
    """Combined MSE + relative-L2 loss restricted to fluid cells.

    The previous MAE-only formulation made the trivial constant-zero
    prediction a local optimum at MAE = mean(|target|), since wind components
    have zero mean. Adding a squared term scaled by the target's L2 norm
    penalises the magnitude-collapse mode and is the same target rel-L2
    metric the test set is scored on.
    """
    if fluid is None:
        return F.mse_loss(pred, target)
    m = (fluid > 0.5).to(pred).unsqueeze(1)        # (B, 1, Z, Y, X)
    diff_sq = (pred - target).pow(2) * m
    mse = diff_sq.sum() / m.sum().clamp_min(1.0) / pred.shape[1]
    target_sq = (target.pow(2) * m).sum().clamp_min(1e-6)
    rel = diff_sq.sum() / target_sq
    return mse + rel


@dataclass
class AMPContext:
    enabled: bool
    device_type: str

    def autocast(self):
        return torch.amp.autocast(device_type=self.device_type, enabled=self.enabled)

    def scaler(self):
        return torch.amp.GradScaler(device="cuda",
                                    enabled=self.enabled and self.device_type == "cuda")


def save_summary(out_dir: Path, summary: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def aggregate_metrics(rows: list[dict]) -> dict:
    if not rows:
        # Same key set as the populated branch, so a consumer keyed on
        # slab_mae_std does not KeyError only on empty splits.
        return {"rel_l2_mean": float("nan"), "rel_l2_std": float("nan"),
                "slab_mae_mean": float("nan"), "slab_mae_std": float("nan"),
                "slab_mae_unmasked_mean": float("nan"),
                "spectrum_err_mean": float("nan")}
    r = np.asarray([r["rel_l2"] for r in rows])
    s = np.asarray([r["slab_mae"] for r in rows])
    e = np.asarray([r["spectrum_err"] for r in rows])
    # The unmasked slab MAE is kept only so the new masked column can be
    # compared against the archived one; it is never the reported metric.
    su = np.asarray([r.get("slab_mae_unmasked", np.nan) for r in rows])
    return {
        "rel_l2_mean":      float(r.mean()), "rel_l2_std": float(r.std()),
        "slab_mae_mean":    float(s.mean()), "slab_mae_std": float(s.std()),
        "slab_mae_unmasked_mean": float(np.nanmean(su)) if su.size else float("nan"),
        "spectrum_err_mean": float(e.mean()),
    }


def train_dl_reconstructor(model: torch.nn.Module, ds: Task5Dataset, splits: dict,
                           cfg: dict, device: torch.device, out_dir: Path,
                           forward_fn: Callable[[torch.nn.Module, dict, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                           baseline_name: str) -> dict:
    """Generic DL training loop.

    ``forward_fn(model, sample_batch_dict, device)`` returns
        (pred (B, 3, Z, Y, X), target (B, 3, Z, Y, X), fluid (B, Z, Y, X)).
    """
    from torch.utils.data import DataLoader, Subset
    bs = int(cfg.get("batch_size", 1))
    epochs = int(cfg.get("epochs", 40))
    lr = float(cfg.get("lr", 1e-3))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    amp = AMPContext(enabled=use_amp, device_type=device.type)
    scaler = amp.scaler()

    train_dl = DataLoader(Subset(ds, splits["train"]), batch_size=bs, shuffle=True, num_workers=0)
    val_dl = DataLoader(Subset(ds, splits["val"]), batch_size=1, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 1e-3)))
    # Validation set is typically only 2 cases on the IE split, which makes
    # the per-epoch val-loss curve dominated by noise. Track the train+val
    # weighted average instead and apply early-stopping only after a warmup
    # so the best_state is never the random initialisation.
    warmup = int(cfg.get("warmup_epochs", max(5, epochs // 4)))
    # Like-for-like sweep protocol (T3-04): with train_n_s_sweep the training
    # (and val) samples draw n_s from the sweep tiers, so the single trained
    # model is on-design at every point of the sensor-efficiency curve.
    protocol = sweep_protocol(cfg, trained=True)
    enable_train_n_s_tiers(ds, protocol, bs)
    best_score = float("inf"); best_state = None; history = []
    for ep in range(epochs):
        model.train(); tr_loss = 0.0; t0 = time.time()
        for batch in train_dl:
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                pred, tgt, fluid = forward_fn(model, batch, device)
                loss = masked_field_loss(pred, tgt, fluid)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_dl))

        val_loss = tr_loss
        if len(val_dl) > 0:
            model.eval(); vs = 0.0
            with torch.no_grad():
                for batch in val_dl:
                    pred, tgt, fluid = forward_fn(model, batch, device)
                    vs += float(masked_field_loss(pred, tgt, fluid).item())
            val_loss = vs / len(val_dl)
        history.append({"epoch": ep, "train_loss": tr_loss,
                        "val_loss": val_loss, "dt": time.time() - t0})
        # Score = 0.5 * train + 0.5 * val. Below the warmup threshold,
        # never accept (so random init is never picked); above, use the
        # combined score which is stable even with 2-case val sets.
        score = 0.5 * tr_loss + 0.5 * val_loss
        if ep >= warmup and score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        # Warmup never produced a candidate (epochs <= warmup); take the
        # final state, which is the most-trained one.
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # Test-time n_s is the configured one, never a randomised draw.
    ds.set_train_n_s_tiers(None)

    # test evaluation
    model.eval()
    rows, timings = [], []
    with torch.no_grad():
        for i in splits["test"]:
            sample = ds[i]
            batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
            t0 = time.time()
            pred, tgt, _ = forward_fn(model, batch, device)
            timings.append(time.time() - t0)
            rows.append(eval_sample(apply_fluid_mask(pred[0].detach().cpu().float(),
                                                     sample["fluid"].float()),
                                    sample))

    def predict_one(sample):
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}
        with torch.no_grad():
            pred, _, _ = forward_fn(model, batch, device)
        return apply_fluid_mask(pred[0].detach().cpu().float(),
                                sample["fluid"].float())

    agg = aggregate_metrics(rows)
    curve, protocol = maybe_sensor_efficiency(ds, splits["test"], predict_one,
                                              cfg, trained=True)
    summary = {"baseline": baseline_name, "n_test": len(splits["test"]),
               "best_combined_score": float(best_score), "history": history,
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)


def run_classical(ds: Task5Dataset, splits: dict,
                  predict_fn: Callable[[dict], torch.Tensor],
                  baseline_name: str, out_dir: Path,
                  n_eval_sweep: bool = True,
                  cfg: dict | None = None) -> dict:
    """Run a no-training baseline end-to-end: report test metrics + sensor
    efficiency curve + timing. ``predict_fn`` may be stateful (e.g. POD-fitted)."""
    cfg = cfg or {}
    rows, timings = [], []
    for i in splits["test"]:
        sample = ds[i]
        t0 = time.time()
        pred = apply_fluid_mask(predict_fn(sample).detach().cpu().float(),
                                sample["fluid"].float())
        timings.append(time.time() - t0)
        rows.append(eval_sample(pred, sample))
    agg = aggregate_metrics(rows)
    if n_eval_sweep:
        curve, protocol = maybe_sensor_efficiency(ds, splits["test"], predict_fn,
                                                  cfg, trained=False)
    else:
        curve, protocol = {}, {"protocol": "sweep disabled by caller",
                               "excluded": True}
    summary = {"baseline": baseline_name, "n_test": len(splits["test"]),
               "inference_time_mean_s": float(np.mean(timings)) if timings else 0.0,
               **sweep_summary_fields(ds, curve, protocol), **agg}
    return save_summary(out_dir, summary)


def pod_basis(ds, train_ids, n_modes: int):
    """POD by the method of snapshots. Returns (mean (M,), modes (M, K), lam (K,)).

    The direct route, ``np.linalg.svd(A, full_matrices=False)`` on the
    (n_snapshots, M) centred snapshot matrix, is what the original 16-case
    corpus used and it does not survive the corpus expansion: at 143 cases the
    IE split trains on 124 fields of 3 x 31 x 872 x 1122, so A alone is 45 GB
    and LAPACK's Vt is another 45 GB on top of the list, the stack copy and the
    centred copy. Three baselines running concurrently pushed the box past
    340 GB resident before this was replaced.

    With n = 124 snapshots and M = 91e6 cells, n << M, so the eigendecomposition
    of the n x n Gram matrix gives the same leading modes for a fraction of the
    memory. This is the standard POD formulation for this shape, not an
    approximation: for A = U S V^T, A A^T = U S^2 U^T, and V = A^T U / S.

    Peak memory is now the snapshot matrix (filled in place, no list and no
    stack copy) plus the M x K basis, about 54 GB at K = 24 instead of ~180 GB.
    """
    import numpy as np
    n = len(train_ids)
    if n == 0:
        return (np.zeros(1, dtype=np.float32), np.zeros((1, 1), dtype=np.float32),
                np.zeros(1, dtype=np.float32))
    first = ds.payload(train_ids[0])["field"].numpy().astype(np.float32).reshape(-1)
    S = np.empty((n, first.size), dtype=np.float32)
    S[0] = first
    del first
    for j, i in enumerate(train_ids[1:], start=1):
        S[j] = ds.payload(i)["field"].numpy().astype(np.float32).reshape(-1)

    mu = S.mean(axis=0)
    S -= mu[None]                       # centre in place; no second copy

    # Forming the Gram matrix squares the condition number, so the trailing
    # modes lose float32 precision. G is only n x n, so the eigendecomposition
    # is promoted to float64 at negligible cost; that recovers the accuracy of
    # the direct SVD on every mode that carries energy.
    G = (S @ S.T).astype(np.float64)    # (n, n)
    w, U = np.linalg.eigh(G)            # ascending
    order = np.argsort(w)[::-1]
    K = min(n_modes, n)
    order = order[:K]
    lam_raw = np.maximum(w[order], 0.0)
    sig = np.sqrt(lam_raw)
    modes = S.T @ U[:, order].astype(np.float32)   # (M, K)
    modes /= np.maximum(sig, 1e-12).astype(np.float32)[None, :]
    lam = (lam_raw / max(n - 1, 1)).astype(np.float32)
    return mu.astype(np.float32), modes.astype(np.float32), lam
