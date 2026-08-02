"""B1b: 3D ordinary kriging surrogate. No gradient training, fit per test case.

What the row used to be: the training cases were averaged after rotating only
the velocity COMPONENTS (the spatial field was left unrotated, so every wake
kept pointing the wrong way), and that mean was counter-rotated for the test
direction. There was no kernel, no variogram and no interpolation anywhere in
the file, and the rotation was applied to z-scored channels, where u*cos+v*sin
mixes quantities with different means and different standard deviations and is
not a rotation at all. The corpus holds 16 real directional solves per slot, so
synthesising a direction by rotating vectors was also unnecessary.

What it is now: ordinary kriging of the residual field over the joint domain of
space and inflow direction.

  * Trend: the per-voxel mean of the training cases that share the test case's
    reference speed and seasonal scenario. Training data only.
  * Residual: each such training case minus that trend, in m/s.
  * Covariance: separable exponential,
        C(h_s, h_c) = sill * exp(-h_s / a_s) * exp(-h_c / a_c) + nugget * 1{h=0},
    with the spatial range a_s fitted on within-case pairs and the directional
    range a_c on same-location cross-case pairs, per output channel.
  * Prediction: ordinary kriging (unbiasedness constraint, unknown mean) of the
    residual at the test direction on every coarse node, in blocks, then the
    trend is added back.

Kriging the full 32 x 384 x 384 crop is not practical (the dense system is over
the observations, but the prediction side is 4.7e6 nodes per channel), so the
whole fit lives on a coarse grid of block means and the result is trilinearly
resampled back onto the crop. The coarsening factors travel in summary.json;
they are the honest statement of what resolution this baseline actually
resolves, and a coarse statistical interpolator is exactly what the Task 1
table wants as its classical reference.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.laat_dataset import LAATDataset
from data.splits import split_cases
from models.task1_surrogate._eval import (
    dataset_norm_stats, evaluate_field, summarise_field_metrics, timed_forward)
from models.task1_surrogate._grid import spacing_m

# Prediction nodes per solve of the kriging system. Keeps the (block x n_obs)
# kernel matrix in the tens of megabytes.
PREDICT_BLOCK = 4096
# Relative jitter on the covariance diagonal, so a duplicated observation
# location cannot make the system singular.
JITTER = 1e-8


# --------------------------------------------------------------------------
# grid helpers
# --------------------------------------------------------------------------
def block_mean(arr: np.ndarray, factors: tuple[int, int, int]) -> np.ndarray:
    """Coarsen (C, Z, Y, X) by block averaging, edge-padding the remainder."""
    a = np.asarray(arr, dtype="float64")
    if a.ndim != 4:
        raise ValueError("block_mean expects (C, Z, Y, X)")
    fz, fy, fx = (int(f) for f in factors)
    if min(fz, fy, fx) < 1:
        raise ValueError("coarsen factors must be >= 1")
    pads = [(0, 0)] + [(0, (-n) % f) for n, f in zip(a.shape[1:], (fz, fy, fx))]
    a = np.pad(a, pads, mode="edge")
    C, Z, Y, X = a.shape
    a = a.reshape(C, Z // fz, fz, Y // fy, fy, X // fx, fx)
    return a.mean(axis=(2, 4, 6))


def node_coords_m(shape: tuple[int, int, int], factors: tuple[int, int, int],
                  spacing: tuple[float, float, float]) -> np.ndarray:
    """(N, 3) cell-centre coordinates of a coarse grid, in metres."""
    Zc, Yc, Xc = shape
    fz, fy, fx = factors
    dz, dy, dx = spacing
    z = (np.arange(Zc) + 0.5) * fz * dz
    y = (np.arange(Yc) + 0.5) * fy * dy
    x = (np.arange(Xc) + 0.5) * fx * dx
    gz, gy, gx = np.meshgrid(z, y, x, indexing="ij")
    return np.stack([gz.ravel(), gy.ravel(), gx.ravel()], axis=1)


def upsample_to(coarse: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Trilinearly resample (C, Zc, Yc, Xc) back onto the crop grid."""
    t = torch.from_numpy(np.ascontiguousarray(coarse, dtype="float32")).unsqueeze(0)
    up = F.interpolate(t, size=tuple(int(s) for s in shape), mode="trilinear",
                       align_corners=False)
    return up[0].numpy()


def circular_distance_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise |a - b| on the direction circle, in degrees, shape (len(a), len(b))."""
    d = np.abs(np.asarray(a, dtype="float64")[:, None]
               - np.asarray(b, dtype="float64")[None, :]) % 360.0
    return np.minimum(d, 360.0 - d)


# --------------------------------------------------------------------------
# variogram
# --------------------------------------------------------------------------
def empirical_variogram(lag: np.ndarray, diff: np.ndarray, n_bins: int = 12,
                        max_lag: float | None = None):
    """Binned semivariance 0.5 * mean((z_i - z_j)^2) against lag.

    Returns (centres, gamma, counts) over the bins that hold at least one pair.
    """
    lag = np.asarray(lag, dtype="float64").ravel()
    diff = np.asarray(diff, dtype="float64").ravel()
    if lag.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if max_lag is None:
        max_lag = float(lag.max())
    if max_lag <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    edges = np.linspace(0.0, max_lag, n_bins + 1)
    which = np.clip(np.digitize(lag, edges) - 1, 0, n_bins - 1)
    semi = 0.5 * diff ** 2
    counts = np.bincount(which, minlength=n_bins).astype("float64")
    sums = np.bincount(which, weights=semi, minlength=n_bins)
    lags = np.bincount(which, weights=lag, minlength=n_bins)
    keep = counts > 0
    return lags[keep] / counts[keep], sums[keep] / counts[keep], counts[keep]


def fit_exponential_variogram(centres: np.ndarray, gamma: np.ndarray,
                              counts: np.ndarray, fallback_sill: float) -> dict:
    """Least-squares fit of nugget + sill * (1 - exp(-h / range)).

    The range is grid-searched on a log scale and the two linear coefficients
    are solved in closed form for each candidate, which is deterministic and
    needs no optimiser. Non-negativity is imposed by clipping and refitting the
    remaining free coefficient.
    """
    centres = np.asarray(centres, dtype="float64")
    gamma = np.asarray(gamma, dtype="float64")
    counts = np.asarray(counts, dtype="float64")
    positive = centres > 0
    if positive.sum() < 2 or not np.isfinite(gamma).any():
        return {"nugget": 0.0, "sill": float(max(fallback_sill, 1e-12)),
                "range": float(max(centres.max(), 1.0)) / 3.0, "fitted": False}
    h, g, w = centres[positive], gamma[positive], counts[positive]
    best = None
    for rng_ in np.geomspace(max(h.min(), 1e-6) / 2.0, h.max() * 4.0, 48):
        basis = np.stack([np.ones_like(h), 1.0 - np.exp(-h / rng_)], axis=1)
        # sqrt weights, so the solved objective is the same sum(w * r^2) that
        # picks the winning range below
        sw = np.sqrt(w)
        wb = basis * sw[:, None]
        try:
            coef, *_ = np.linalg.lstsq(wb, g * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        nugget, sill = float(coef[0]), float(coef[1])
        if nugget < 0.0:                    # refit the sill with nugget pinned at 0
            nugget = 0.0
            denom = float(np.sum(w * (1.0 - np.exp(-h / rng_)) ** 2))
            sill = float(np.sum(w * g * (1.0 - np.exp(-h / rng_))) / denom) if denom > 0 else 0.0
        if sill <= 0.0:
            continue
        pred = nugget + sill * (1.0 - np.exp(-h / rng_))
        sse = float(np.sum(w * (g - pred) ** 2))
        if best is None or sse < best[0]:
            best = (sse, nugget, sill, float(rng_))
    if best is None:
        return {"nugget": 0.0, "sill": float(max(fallback_sill, 1e-12)),
                "range": float(h.max()) / 3.0, "fitted": False}
    _sse, nugget, sill, rng_ = best
    return {"nugget": nugget, "sill": sill, "range": rng_, "fitted": True}


# --------------------------------------------------------------------------
# ordinary kriging
# --------------------------------------------------------------------------
def separable_covariance(xyz_a: np.ndarray, cond_a: np.ndarray,
                         xyz_b: np.ndarray, cond_b: np.ndarray,
                         params: dict) -> np.ndarray:
    """sill * exp(-h_s / a_s) * exp(-h_c / a_c) between two point sets."""
    d2 = ((np.asarray(xyz_a, dtype="float64")[:, None, :]
           - np.asarray(xyz_b, dtype="float64")[None, :, :]) ** 2).sum(axis=2)
    hs = np.sqrt(np.maximum(d2, 0.0))
    out = np.exp(-hs / max(params["range_s"], 1e-9))
    if params.get("range_c") is not None and cond_a is not None and cond_b is not None:
        hc = circular_distance_deg(cond_a, cond_b)
        out = out * np.exp(-hc / max(params["range_c"], 1e-9))
    return params["sill"] * out


def ordinary_kriging(obs_xyz: np.ndarray, obs_cond, obs_val: np.ndarray,
                     q_xyz: np.ndarray, q_cond, params: dict,
                     block: int = PREDICT_BLOCK) -> np.ndarray:
    """Ordinary-kriging prediction of ``obs_val`` at the query points.

    The system is the classic saddle-point form with a Lagrange multiplier for
    the unbiasedness constraint sum(w) = 1, so the mean is treated as unknown
    (that is what makes it *ordinary* rather than simple kriging). It is
    inverted once and applied to the query points in blocks.
    """
    obs_xyz = np.asarray(obs_xyz, dtype="float64")
    obs_val = np.asarray(obs_val, dtype="float64").ravel()
    q_xyz = np.asarray(q_xyz, dtype="float64")
    n = obs_xyz.shape[0]
    if n == 0 or obs_val.size != n:
        raise ValueError("ordinary_kriging needs one value per observation point")
    C = separable_covariance(obs_xyz, obs_cond, obs_xyz, obs_cond, params)
    C[np.diag_indices(n)] += params["nugget"] + JITTER * max(params["sill"], 1e-12)
    A = np.ones((n + 1, n + 1), dtype="float64")
    A[:n, :n] = C
    A[n, n] = 0.0
    A_inv = np.linalg.inv(A)
    out = np.empty(q_xyz.shape[0], dtype="float64")
    for s in range(0, q_xyz.shape[0], block):
        e = min(s + block, q_xyz.shape[0])
        qc = None if q_cond is None else np.asarray(q_cond, dtype="float64")[s:e]
        k = separable_covariance(q_xyz[s:e], qc, obs_xyz, obs_cond, params)
        rhs = np.concatenate([k, np.ones((e - s, 1))], axis=1)
        w = rhs @ A_inv
        out[s:e] = w[:, :n] @ obs_val
    return out


def fit_channel_params(res: np.ndarray, loc_xyz: np.ndarray, dirs: np.ndarray,
                       n_bins: int = 12) -> dict:
    """Fit the separable covariance of one channel from the training residuals.

    ``res`` is (n_case, n_loc): the residual of every selected training case at
    every observation location. The spatial range comes from pairs inside one
    case, the directional range from pairs of cases at one location, so the two
    lags are never confounded.
    """
    n_case, n_loc = res.shape
    iu, ju = np.triu_indices(n_loc, k=1)
    hs = np.linalg.norm(loc_xyz[iu] - loc_xyz[ju], axis=1)
    d_space = np.concatenate([res[c, iu] - res[c, ju] for c in range(n_case)])
    h_space = np.tile(hs, n_case)
    var = float(np.var(res)) if res.size else 1.0
    cs, gs, ns = empirical_variogram(h_space, d_space, n_bins=n_bins,
                                     max_lag=float(hs.max()) if hs.size else None)
    sp = fit_exponential_variogram(cs, gs, ns, var)

    if n_case > 1:
        ic, jc = np.triu_indices(n_case, k=1)
        hc = circular_distance_deg(dirs, dirs)[ic, jc]
        d_cond = np.concatenate([res[ic, l] - res[jc, l] for l in range(n_loc)])
        h_cond = np.tile(hc, n_loc)
        cc, gc, nc = empirical_variogram(h_cond, d_cond, n_bins=min(n_bins, 8),
                                         max_lag=180.0)
        cp = fit_exponential_variogram(cc, gc, nc, var)
        range_c = cp["range"]
    else:
        # one training case at this condition: the directional kernel carries no
        # information, so make it flat rather than invent a correlation length
        cp = {"nugget": 0.0, "sill": var, "range": float("inf"), "fitted": False}
        range_c = 1e9
    sill = 0.5 * (sp["sill"] + cp["sill"])
    return {"sill": float(max(sill, 1e-12)), "nugget": float(max(sp["nugget"], 0.0)),
            "range_s": float(sp["range"]), "range_c": float(range_c),
            "variogram_spatial_fitted": bool(sp["fitted"]),
            "variogram_directional_fitted": bool(cp["fitted"])}


# --------------------------------------------------------------------------
# baseline entry point
# --------------------------------------------------------------------------
def _denormalised(sample_field: torch.Tensor, norm_stats: dict | None) -> np.ndarray:
    f = sample_field.numpy().astype("float64")
    if not norm_stats:
        return f
    mean = np.asarray(norm_stats["mean"], dtype="float64").reshape(-1, 1, 1, 1)
    std = np.clip(np.asarray(norm_stats["std"], dtype="float64"), 1e-6, None).reshape(-1, 1, 1, 1)
    return f * std[: f.shape[0]] + mean[: f.shape[0]]


def train_and_evaluate(cfg, split, held_out_city, seed, out_dir):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    index_path = Path(cfg["index"])
    ds = LAATDataset(index_path,
                     variables=tuple(cfg.get("variables", ("u_avg_u", "u_avg_v", "u_avg_w", "tke"))),
                     crop_z=tuple(cfg.get("crop_z", (0, 32))),
                     crop_xy=cfg.get("crop_xy"))
    splits = split_cases(index_path, kind=split, held_out_city=held_out_city, seed=seed)
    norm_stats = dataset_norm_stats(ds)

    coarsen = tuple(int(v) for v in cfg.get("coarsen", (2, 8, 8)))
    n_loc = int(cfg.get("n_obs_locations", 64))
    # The dense system is (n_case x n_loc + 1) squared, so the neighbourhood
    # size has to be capped or a relaxed match would try to invert a 7000-node
    # matrix per channel per test case.
    max_obs = int(cfg.get("max_observations", 1200))
    n_bins = int(cfg.get("variogram_bins", 12))
    dz, dy, dx = spacing_m(ds, cfg)

    # --- "training": read every training case once, coarsen it, keep it in m/s
    t0 = time.time()
    coarse, meta = [], []
    for i in splits["train"]:
        s = ds[i]
        coarse.append(block_mean(_denormalised(s["field"], norm_stats), coarsen))
        meta.append({"speed": float(s["inflow_speed"]),
                     "direction": float(s["inflow_direction"]),
                     "scenario": str(s.get("scenario", "annual"))})
    if not coarse:
        raise ValueError("kriging needs a non-empty training split")
    coarse = np.stack(coarse)                      # (M, C, Zc, Yc, Xc)
    M, C, Zc, Yc, Xc = coarse.shape
    flat = coarse.reshape(M, C, -1)                # (M, C, Nc)
    node_xyz = node_coords_m((Zc, Yc, Xc), coarsen, (dz, dy, dx))
    n_nodes = node_xyz.shape[0]
    loc_idx = rng.choice(n_nodes, size=min(n_loc, n_nodes), replace=False)
    loc_xyz = node_xyz[loc_idx]
    fit_dt = time.time() - t0
    print(f"[kriging] {M} training cases on a {Zc}x{Yc}x{Xc} coarse grid "
          f"(coarsen={coarsen}), {len(loc_idx)} observation locations, "
          f"prep {fit_dt:.1f}s", flush=True)

    speeds = np.array([m["speed"] for m in meta])
    scenarios = np.array([m["scenario"] for m in meta])
    dirs_all = np.array([m["direction"] for m in meta])

    records = []
    timings = []
    diag = []
    grid_shape = tuple(ds[0]["field"].shape[-3:])
    for i in splits["test"]:
        s = ds[i]
        speed = float(s["inflow_speed"])
        direction = float(s["inflow_direction"])
        scenario = str(s.get("scenario", "annual"))
        with timed_forward(timings):
            # Condition-matched neighbourhood: same reference speed and the same
            # seasonal scenario, so the only coordinate left to interpolate over
            # is the inflow direction. Relaxed in two documented steps when the
            # split leaves too few cases for a variogram.
            sel = np.where((speeds == speed) & (scenarios == scenario))[0]
            match = "speed+scenario"
            if sel.size < 2:
                sel = np.where(speeds == speed)[0]
                match = "speed"
            if sel.size < 2:
                sel = np.arange(M)
                match = "all_training_cases"
            per_case = max(4, min(len(loc_idx), max_obs // max(int(sel.size), 1)))
            use_idx = loc_idx[:per_case]
            use_xyz = loc_xyz[:per_case]
            sub = flat[sel]                                  # (m, C, Nc)
            trend = sub.mean(axis=0)                         # (C, Nc)
            resid = sub - trend[None]                        # (m, C, Nc)
            dirs = dirs_all[sel]
            pred_flat = np.empty_like(trend)
            params_used = []
            for ch in range(C):
                params = fit_channel_params(resid[:, ch][:, use_idx], use_xyz, dirs,
                                            n_bins=n_bins)
                obs_xyz = np.repeat(use_xyz[None], sel.size, axis=0).reshape(-1, 3)
                obs_cond = np.repeat(dirs, len(use_idx))
                obs_val = resid[:, ch][:, use_idx].reshape(-1)
                kriged = ordinary_kriging(obs_xyz, obs_cond, obs_val, node_xyz,
                                          np.full(n_nodes, direction), params)
                pred_flat[ch] = trend[ch] + kriged
                params_used.append(params)
            pred_phys = upsample_to(pred_flat.reshape(C, Zc, Yc, Xc), grid_shape)
            # back into the space the dataset fed the other baselines, so the
            # metric block compares like with like
            if norm_stats:
                mean = np.asarray(norm_stats["mean"], dtype="float32").reshape(-1, 1, 1, 1)
                std = np.clip(np.asarray(norm_stats["std"], dtype="float32"), 1e-6, None
                              ).reshape(-1, 1, 1, 1)
                pred_fed = (pred_phys - mean[:C]) / std[:C]
            else:
                pred_fed = pred_phys
            pred = torch.from_numpy(np.ascontiguousarray(pred_fed, dtype="float32"))
        tgt = s["field"]
        rec = evaluate_field(pred[:3], tgt[:3], mask=s["mask"], norm_stats=norm_stats)
        rec["n_neighbour_cases"] = float(sel.size)
        records.append(rec)
        diag.append({"case_id": s.get("case_id", ""), "match": match,
                     "n_neighbour_cases": int(sel.size),
                     "n_observations": int(sel.size * len(use_idx)),
                     "variogram": [{k: v for k, v in p.items()} for p in params_used]})

    summary = {
        "baseline": "kriging",
        "method": "ordinary kriging of the residual over (space, inflow direction), "
                  "separable exponential covariance",
        "coarsen_zyx": list(coarsen),
        "coarse_shape": [int(Zc), int(Yc), int(Xc)],
        "grid_spacing_m": {"dz": dz, "dy": dy, "dx": dx},
        "n_obs_locations": int(len(loc_idx)),
        "max_observations": max_obs,
        "upsampling": "trilinear from the coarse grid to the crop grid",
        "n_train_cases": int(M),
        **summarise_field_metrics(records, timings, device="cpu"),
        "n_test": len(splits["test"]),
        "per_case": diag,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
