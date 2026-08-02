"""Shared helpers for Task 5 noise-propagation baselines.

Two rules the baselines in this package must obey:

  - A baseline never reads a label array (``spl_dba``, ``spl_still``,
    ``freefield_dba``, ``diff_dba``, ``delta``, ``spl_band``) as an input to its
    own prediction. Anything it needs is recomputed here from the source
    geometry and the fluid mask, which is what a user would have to run. Sharing
    a physical formula with the reference solver is fine; reading the reference
    solver's cached intermediate arrays is not, because the resulting table is
    an algebraic decomposition of the label rather than a model comparison.
  - The prediction timer covers the whole prediction path, including any physics
    a baseline calls itself. The cost of materialising the label is timed
    separately and reported under its own key, so a speedup can only ever be
    formed from comparable quantities.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from data.task5_acoustic import (
    iso9613_alpha_db_per_km, a_weighted_spl, source_directivity_db,
    max_source_range_m, SourceConfig, F_BANDS_HZ,
    DEFAULT_LW_DBA, DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR,
)
from data.task5_dataset import (   # GT_CACHE_KEY: the one canonical cache key
    Task5NoiseDataset, split_indices, resolve_gt_cache_dir, GT_CACHE_KEY,  # noqa: F401
)
from metrics.acoustic_metrics import (spl_l2, max_spl_deviation, shadow_iou,
                                       aggregate_acoustic_metrics)

# Label arrays a baseline must not consume as prediction input.
LABEL_KEYS = ("spl_dba", "spl_still", "freefield_dba", "diff_dba",
              "delta", "shadow_mask", "spl_band")


def load_task5(cfg: dict, split: str, held_out_city: str, seed: int):
    # One canonical key (``gt_cache_dir``) and one canonical default, shared
    # with scripts/precompute_t5_gt.py through resolve_gt_cache_dir, so the
    # baselines can never read a different cache from the one the driver built.
    gt_cache = str(resolve_gt_cache_dir(cfg))
    from data.task5_acoustic import (
        DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR, GROUND_LEVEL_IDX,
    )
    ds = Task5NoiseDataset(
        manifest_path=cfg["index"],
        n_src_x=cfg.get("n_src_x", 4),
        n_src_y=cfg.get("n_src_y", 4),
        src_z_m=cfg.get("src_z_m", DEFAULT_SRC_Z_RR),
        rec_z_m=cfg.get("rec_z_m", DEFAULT_REC_Z_RR),
        ground_idx=cfg.get("ground_idx", GROUND_LEVEL_IDX),
        lw_dba=cfg.get("lw_dba", 80.0),
        seed=seed,
        gt_cache_dir=gt_cache,
    )
    sp = split_indices(ds, split, held_out_city, seed=seed)
    return ds, sp


# ---------------------------------------------------------------------------
# Independent physics available to every baseline
# ---------------------------------------------------------------------------

def sample_geometry(sample: dict, src_z_m: float | None = None,
                    rec_z_m: float | None = None):
    """(Y, X, dx, sx, sy, src_z, rec_z) read from the sample's own inputs.

    Heights come from the sample when the dataset provides them (the diffraction
    redesign re-references everything to the LES floor); the caller's defaults
    are only a fallback for older payloads.
    """
    fluid = np.asarray(sample["fluid"])
    Y, X = fluid.shape[-2], fluid.shape[-1]
    dx = float(sample["dx"])
    sx = float(np.asarray(sample["src_xy"]).ravel()[0])
    sy = float(np.asarray(sample["src_xy"]).ravel()[1])
    sz = float(sample.get("src_z", src_z_m if src_z_m is not None
                          else DEFAULT_SRC_Z_RR))
    rz = float(sample.get("rec_z", rec_z_m if rec_z_m is not None
                          else DEFAULT_REC_Z_RR))
    return Y, X, dx, sx, sy, sz, rz


def free_field_band(sample: dict, src_z_m: float | None = None,
                    lw_dba: float = DEFAULT_LW_DBA,
                    rec_z_m: float | None = None) -> np.ndarray:
    """Free-field per-band SPL (N_band, Y, X): spreading + ISO 9613 + cardioid.

    Computed from the source position and the receiver plane only, exactly the
    inputs a user has. It shares the physical formulas with the reference solver
    but runs its own propagation; no label array is read.
    """
    Y, X, dx, sx, sy, sz, rz = sample_geometry(sample, src_z_m, rec_z_m)
    src = SourceConfig(x_m=sx, y_m=sy, z_m=sz, lw_dba=float(lw_dba))
    x_axis = (np.arange(X) + 0.5) * dx
    y_axis = (np.arange(Y) + 0.5) * dx
    xx, yy = np.meshgrid(x_axis, y_axis)
    dxr = (xx - sx).astype(np.float32)
    dyr = (yy - sy).astype(np.float32)
    dzr = float(rz) - float(sz)
    r = np.maximum(np.sqrt(dxr ** 2 + dyr ** 2 + dzr ** 2), 1.0)
    spreading = -20.0 * np.log10(r) - 11.0
    rec_dir = np.stack([dxr / r, dyr / r, np.full_like(r, dzr) / r], axis=-1)
    direct = source_directivity_db(rec_dir, src)
    alpha = iso9613_alpha_db_per_km(F_BANDS_HZ)
    abs_band = -np.einsum("b,yx->byx", alpha, r / 1000.0)
    lw_per_band = float(lw_dba) - 10.0 * np.log10(float(len(F_BANDS_HZ)))
    return (lw_per_band + spreading[None] + direct[None] + abs_band).astype(np.float32)


def free_field_dba(sample: dict, src_z_m: float | None = None,
                   lw_dba: float = DEFAULT_LW_DBA,
                   rec_z_m: float | None = None) -> np.ndarray:
    """A-weighted free-field SPL (Y, X) from the sample's own geometry."""
    return a_weighted_spl(free_field_band(sample, src_z_m, lw_dba, rec_z_m),
                          axis=0).astype(np.float32)


def own_diffraction_band(sample: dict, src_z_m: float | None = None,
                         rec_z_m: float | None = None,
                         n_az: int = 144) -> np.ndarray:
    """Independent Maekawa barrier-diffraction solve (N_band, Y, X), dB >= 0.

    Runs the solver on the sample's own fluid mask and source geometry. This is
    an honest part of a physics-hybrid baseline's prediction path (and is timed
    as such); it is NOT the reference's cached ``diff_dba`` array.
    """
    from data.task5_diffraction import barrier_diffraction_band
    Y, X, dx, sx, sy, sz, rz = sample_geometry(sample, src_z_m, rec_z_m)
    fluid = np.asarray(sample["fluid"], dtype=np.float32)
    dz = float(sample["dz"])
    att, _ = barrier_diffraction_band(
        fluid, dx, dz, (sx, sy), src_z_m=sz, rec_z_m=rz, n_az=n_az,
        r_max_m=max_source_range_m(Y, X, dx, sx, sy))
    return att.astype(np.float32)


def own_still_air_band(sample: dict, src_z_m: float | None = None,
                       lw_dba: float = DEFAULT_LW_DBA,
                       rec_z_m: float | None = None,
                       n_az: int = 144) -> np.ndarray:
    """Free field minus the baseline's own diffraction solve (N_band, Y, X)."""
    return (free_field_band(sample, src_z_m, lw_dba, rec_z_m)
            - own_diffraction_band(sample, src_z_m, rec_z_m, n_az)).astype(np.float32)


# ---------------------------------------------------------------------------
# Label provenance
# ---------------------------------------------------------------------------

def label_provenance() -> dict:
    """Limits of the reference label, stamped into every summary.

    They constrain how the columns may be read, so they travel with the numbers
    rather than living only in a caption:

      - The PE march resolves the wind term only up to
        ``wind_band_resolved_max_hz`` (500 Hz). The bands above it are not
        marched and now carry a zero wind correction rather than a copy of the
        500 Hz result, so the reported wind term is missing above that ceiling
        instead of being fabricated there. ``wind_band_resolved`` says exactly
        which bands are physical.
      - Consequently the per-band column is a per-band *total* SPL error whose
        wind content lives entirely in the marched bands; the diffraction part
        of it is resolved per band through the Fresnel number, which is why the
        column is still reported. ``band_metrics_are_total_spl`` marks that.
      - The diffraction term is a function of the static building-height map and
        the source/receiver geometry alone, so it is identical across the wind
        solves of one slot. Only the (secondary) wind term separates them, which
        is what the wind columns score.
    """
    from data.task5_pe_footprint import pe_band_coverage
    prov = dict(pe_band_coverage())
    prov.update({
        "diffraction_depends_on_building_mask_only": True,
        # band_l2_* is a per-band total-SPL error (free field minus per-band
        # Maekawa diffraction, plus the wind term where it was marched). It is
        # not a per-band wind result and must not be captioned as one.
        "band_metrics_are_total_spl": True,
    })
    return prov


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_on_split(ds, indices: list[int], predict_fn,
                       include_bands: bool = False) -> dict:
    """Score ``predict_fn`` on ``indices`` and time the full prediction path.

    Two timers are kept apart:
        inference_time_mean_s : everything ``predict_fn`` runs, including any
            physics the baseline solves itself. This is the number a speedup may
            be formed from.
        label_gen_time_mean_s : cost of materialising the reference label for
            one sample, measured only on cache misses (a cache hit is a disk
            read, not a solve, and is reported as such via
            ``label_gen_from_cache``).
    """
    pairs = []
    times = []
    label_times = []
    n_cache_hit = 0
    for i in indices:
        t_lab = time.perf_counter()
        sample = ds[i]
        t_lab = time.perf_counter() - t_lab
        cached = bool(getattr(ds, "last_gt_from_cache", True))
        if cached:
            n_cache_hit += 1
        else:
            label_times.append(t_lab)
        t0 = time.perf_counter()
        out = predict_fn(sample)
        if isinstance(out, tuple) and len(out) == 2:
            pred_wind, pred_delta = out
            pred_band = None
        elif isinstance(out, tuple) and len(out) == 3:
            pred_wind, pred_delta, pred_band = out
        else:
            raise ValueError("predict_fn must return (pred_wind, pred_delta) "
                              "or (pred_wind, pred_delta, pred_band)")
        times.append(time.perf_counter() - t0)
        item = {
            "pred_wind": np.asarray(pred_wind, dtype=np.float32),
            "gt_wind": np.asarray(sample["spl_dba"]),
            "pred_delta": np.asarray(pred_delta, dtype=np.float32),
            "gt_delta": np.asarray(sample["delta"]),
            "dx_m": float(sample["dx"]),
        }
        if "freefield_dba" in sample:
            item["freefield"] = np.asarray(sample["freefield_dba"])
        if include_bands and pred_band is not None and "spl_band" in sample:
            item["pred_band"] = np.asarray(pred_band, dtype=np.float32)
            item["gt_band"] = np.asarray(sample["spl_band"])
        pairs.append(item)
    summary = aggregate_acoustic_metrics(pairs)
    summary.update(label_provenance())
    if times:
        summary["inference_time_mean_s"] = float(np.mean(times))
        summary["inference_time_std_s"] = float(np.std(times))
    if label_times:
        summary["label_gen_time_mean_s"] = float(np.mean(label_times))
        summary["label_gen_n_solved"] = int(len(label_times))
    summary["label_gen_from_cache"] = int(n_cache_hit)
    return summary


def save_summary(out_dir: Path, summary: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.json"
    with path.open("w") as f:
        json.dump(summary, f, indent=2, default=float)
    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(summary, f, indent=2, default=float)
    return path
