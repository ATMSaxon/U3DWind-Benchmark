"""B1c: XGBoost per-voxel regressor for the wind-field surrogate task.

For each of the 4 output channels (u, v, w, tke) we train a separate
XGBRegressor. Features per voxel:
    (x_n, y_n, z_n, dist_to_nearest_solid, sin_dir, cos_dir,
     log1p(speed), mask_value, z_rel_slab, scenario one-hot x3)
To fit in memory we subsample 100k random voxels per training case.
Prediction is dense on test cases. No GPU required.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from models.task1_surrogate.b1e_unet3d import SCENARIO_CHANNELS, resolve_in_channels

# 9 geometric / inflow features plus the seasonal one-hot. This baseline has no
# input planes, so the scenario enters as three extra columns instead.
N_FEATURES = 9 + SCENARIO_CHANNELS


def _make_coords(grid_shape):
    Z, Y, X = grid_shape
    zz = np.linspace(0.0, 1.0, Z, dtype=np.float32)
    yy = np.linspace(0.0, 1.0, Y, dtype=np.float32)
    xx = np.linspace(0.0, 1.0, X, dtype=np.float32)
    gz, gy, gx = np.meshgrid(zz, yy, xx, indexing="ij")
    return gx, gy, gz


def _dist_to_solid(mask_np: np.ndarray) -> np.ndarray:
    """Approximate 3D distance-to-nearest-solid via scipy EDT (fallback: mask)."""
    try:
        from scipy.ndimage import distance_transform_edt
        free = (mask_np == 0).astype(np.float32)
        d = distance_transform_edt(free)
        return d.astype(np.float32)
    except Exception:
        return (1.0 - mask_np).astype(np.float32)


def _build_features(mask_np, speed, direction_deg, grid_shape, scenario_onehot):
    """Per-voxel feature matrix, (N, N_FEATURES).

    ``scenario_onehot`` is the sample's seasonal code; without it the summer,
    winter and annual solves of one angle are the same feature row with three
    different targets, and the trees can only fit their mean.
    """
    gx, gy, gz = _make_coords(grid_shape)
    sin_d = math.sin(direction_deg * math.pi / 180.0)
    cos_d = math.cos(direction_deg * math.pi / 180.0)
    dist = _dist_to_solid(mask_np)
    Z = grid_shape[0]
    z_rel = gz - (1.0 / max(1, Z))  # z relative to near-ground slab
    lsp = math.log1p(float(speed))
    N = mask_np.size
    onehot = np.asarray(scenario_onehot, dtype=np.float32).reshape(-1)
    if onehot.size != SCENARIO_CHANNELS:
        raise ValueError(f"scenario one-hot has {onehot.size} entries, expected "
                         f"{SCENARIO_CHANNELS}")
    feats = np.stack([
        gx.ravel(), gy.ravel(), gz.ravel(),
        dist.ravel(),
        np.full(N, sin_d, dtype=np.float32),
        np.full(N, cos_d, dtype=np.float32),
        np.full(N, lsp, dtype=np.float32),
        mask_np.astype(np.float32).ravel(),
        z_rel.ravel(),
        *[np.full(N, v, dtype=np.float32) for v in onehot],
    ], axis=1)
    return feats


def train_and_evaluate(cfg, split, held_out_city, seed, out_dir):
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    from data.laat_dataset import LAATDataset
    from data.splits import split_cases
    from models.task1_surrogate._eval import (
        dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)

    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("xgboost not installed; pip install xgboost") from exc

    index_path = Path(cfg["index"])
    ds = LAATDataset(index_path,
                     variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
                     crop_z=tuple(cfg.get("crop_z", (0, 32))),
                     crop_xy=cfg.get("crop_xy"))
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    n_sub = int(cfg.get("subsample_per_case", 100_000))
    n_features = resolve_in_channels(cfg, N_FEATURES, key="n_features")

    first = ds[0]
    grid_shape = tuple(first["field"].shape[-3:])

    # Build training set
    Xs, Ys = [], []
    rng = np.random.default_rng(seed)
    for i in splits["train"]:
        s = ds[i]
        mask_np = s["mask"].numpy().astype(np.float32)
        feats = _build_features(mask_np, float(s["inflow_speed"]),
                                float(s["inflow_direction"]), grid_shape,
                                s["scenario_onehot"])
        tgt = s["field"].numpy().reshape(4, -1).T  # (N, 4)
        N = feats.shape[0]
        k = min(n_sub, N)
        idx = rng.choice(N, size=k, replace=False)
        Xs.append(feats[idx]); Ys.append(tgt[idx])
    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)
    print(f"[xgb] train features={X.shape} targets={Y.shape}", flush=True)

    # Train one regressor per channel
    n_estim = int(cfg.get("n_estimators", 200))
    max_depth = int(cfg.get("max_depth", 6))
    lr = float(cfg.get("lr", 0.1))
    models = []
    t0 = time.time()
    for ch in range(4):
        reg = XGBRegressor(n_estimators=n_estim, max_depth=max_depth,
                           learning_rate=lr, tree_method="hist",
                           n_jobs=cfg.get("n_jobs", 4), random_state=seed + ch)
        reg.fit(X, Y[:, ch])
        models.append(reg)
        print(f"[xgb] trained channel {ch} dt={time.time()-t0:.1f}s", flush=True)

    # Validation loss (fallback to train if empty)
    def _dense_predict(sample):
        mask_np = sample["mask"].numpy().astype(np.float32)
        feats = _build_features(mask_np, float(sample["inflow_speed"]),
                                float(sample["inflow_direction"]), grid_shape,
                                sample["scenario_onehot"])
        preds = np.stack([m.predict(feats) for m in models], axis=0)  # (4, N)
        return preds.reshape(4, *grid_shape)

    val_idxs = splits["val"]
    if len(val_idxs) > 0:
        vl = 0.0
        for i in val_idxs:
            s = ds[i]
            p = _dense_predict(s)
            vl += float(np.mean(np.abs(p - s["field"].numpy())))
        vl /= len(val_idxs)
    else:
        vl = float(np.mean(np.abs(
            np.concatenate([m.predict(X).reshape(-1, 1) for m in models], axis=1) - Y)))
    print(f"[xgb] val_l1={vl:.4f}", flush=True)

    # Save models
    for ch, m in enumerate(models):
        m.save_model(str(out_dir / f"xgb_ch{ch}.json"))

    # Test
    records = []
    timings = []
    norm_stats = dataset_norm_stats(ds)
    for i in splits["test"]:
        s = ds[i]
        with timed_forward(timings):
            pred = _dense_predict(s)
        vp = torch.from_numpy(pred[:3])
        vt = s["field"][:3]
        records.append(evaluate_field(vp, vt, mask=s["mask"], norm_stats=norm_stats))

    summary = {
        "val_best_l1": vl,
        "conditioning": {"n_features": n_features, "scenario_onehot": True},
        **summarise_field_metrics(records, timings, device="cpu"),
        "n_test": len(splits["test"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
