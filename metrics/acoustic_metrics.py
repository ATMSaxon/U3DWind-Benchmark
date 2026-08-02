"""Acoustic metrics for Task 5 noise propagation.

All metrics consume 2D ground SPL maps in dB(A). Higher SPL means louder.

    spl_l2(p, g)              root-mean-square SPL error in dB(A)
    max_spl_deviation(p, g)   peak absolute deviation in dB(A)
    wind_delta_rmse(pd, gd)   RMSE of the wind term alone, in dB(A)
    occlusion_shadow_iou(...) IoU of the >= thr dB building-diffraction shadow
    shadow_boundary_distance  mean symmetric distance between the predicted and
                                  the reference shadow contours, in metres
    wind_direction_score(...) signed correlation of the wind modulation
    band_l2(pb, gb)           per-band L2 across the third-octave breakdown

Two design rules follow from the earlier degenerate columns:

  - A discrimination metric must be undefined (NaN, excluded from the mean)
    rather than perfect when the mask it scores is empty. A model that predicts
    no shadow at all used to score IoU = 1 whenever the reference also had none.
  - The wind column must score the wind term, so ``pred_delta`` is always
    ``pred_spl`` minus *the model's own still-air prediction*, never minus a
    free field with no building term. Otherwise a -24 dB diffraction field is
    correlated against a +/- 1 dB wind field.

aggregate_acoustic_metrics(pairs) consumes an iterable of per-sample dicts and
returns a summary suitable for ``summary.json``. NaN entries are dropped from
each mean and counted, so a row that could not be scored on a given column is
visible rather than silently averaged in.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

# Shadow-discrimination thresholds on the A-weighted diffraction loss. 6 dB is
# the physical shadow edge used by the reference solver; 12 dB is reported
# alongside it because in a dense building field the 6 dB shadow can be the
# majority class, and an IoU whose class covers most of the grid is scored by
# prevalence rather than by localisation.
SHADOW_THR_DB = 6.0
SHADOW_THR_DEEP_DB = 12.0

NAN = float("nan")


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _nanmean(vals) -> float:
    v = np.asarray([x for x in vals], dtype=np.float64)
    if v.size == 0 or not np.isfinite(v).any():
        return NAN
    return float(np.nanmean(v[np.isfinite(v)]))


def _nanstd(vals) -> float:
    v = np.asarray([x for x in vals], dtype=np.float64)
    if v.size == 0 or not np.isfinite(v).any():
        return NAN
    return float(np.nanstd(v[np.isfinite(v)]))


def _n_finite(vals) -> int:
    v = np.asarray([x for x in vals], dtype=np.float64)
    return int(np.isfinite(v).sum())


def spl_l2(pred, gt) -> float:
    p = _to_np(pred); g = _to_np(gt)
    return float(np.sqrt(np.mean((p - g) ** 2)))


def max_spl_deviation(pred, gt) -> float:
    p = _to_np(pred); g = _to_np(gt)
    return float(np.max(np.abs(p - g)))


def wind_delta_rmse(pred_delta, gt_delta) -> float:
    """Per-receiver RMSE of the wind modulation, in dB(A).

    ``gt_delta`` is the reference wind-aware field minus the reference
    still-air diffraction field, so this scores the wind term on its own
    scale (order 1 dB(A)) instead of letting the 10+ dB diffraction term
    dominate. A wind-blind baseline predicts delta = 0 and therefore scores
    the RMS magnitude of the reference wind term, which is the honest floor.
    """
    p = _to_np(pred_delta); g = _to_np(gt_delta)
    return float(np.sqrt(np.mean((p - g) ** 2)))


def shadow_iou(pred_delta, gt_delta, threshold_db: float = -1.0) -> float:
    """IoU of the wind-shadow (delta <= threshold). NaN when both are empty.

    Returning 1.0 for an empty union rewarded predicting nothing, so the
    undefined case is now excluded from the aggregate instead of inflating it.
    """
    p = _to_np(pred_delta) <= threshold_db
    g = _to_np(gt_delta) <= threshold_db
    inter = float((p & g).sum()); union = float((p | g).sum())
    if union == 0.0:
        return NAN
    return inter / union


def band_l2(pred_band, gt_band) -> np.ndarray:
    """Per-band L2 across third-octave SPL bands, shape (N_band,)."""
    p = _to_np(pred_band); g = _to_np(gt_band)
    return np.sqrt(np.mean((p - g) ** 2, axis=tuple(range(1, p.ndim))))


def shadow_masks(pred_spl, gt_spl, freefield,
                 threshold_db: float = SHADOW_THR_DB):
    """(predicted, reference) boolean shadow masks on the absolute SPL.

    A cell is shadowed when the free-field level (no buildings) exceeds the
    actual level by ``threshold_db`` dB(A). Defined on the SPL rather than on
    the wind delta, so it isolates the building-diffraction shadow.
    """
    ff = _to_np(freefield)
    p = (ff - _to_np(pred_spl)) >= threshold_db
    g = (ff - _to_np(gt_spl)) >= threshold_db
    return p, g


def occlusion_shadow_iou(pred_spl, gt_spl, freefield,
                         threshold_db: float = SHADOW_THR_DB) -> float:
    """IoU of the building-diffraction shadow. NaN when the union is empty.

    Unlike the wind-delta shadow this is a deep, geometry-determined region, so
    predicting shadow everywhere no longer scores the prevalence: a model must
    localise the shadows that the building layout actually casts. Report it
    together with ``shadow_prevalence`` so a majority-class regime is visible.
    """
    p, g = shadow_masks(pred_spl, gt_spl, freefield, threshold_db)
    inter = float((p & g).sum()); union = float((p | g).sum())
    if union == 0.0:
        return NAN
    return inter / union


def shadow_prevalence(gt_spl, freefield,
                      threshold_db: float = SHADOW_THR_DB) -> float:
    """Fraction of receivers inside the reference shadow at ``threshold_db``."""
    ff = _to_np(freefield)
    g = (ff - _to_np(gt_spl)) >= threshold_db
    return float(g.mean())


def _edt(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (in cells) to the nearest True cell of ``mask``."""
    try:
        from scipy.ndimage import distance_transform_edt
    except Exception:  # pragma: no cover - scipy is a hard dep in practice
        distance_transform_edt = None
    if distance_transform_edt is not None:
        return distance_transform_edt(~mask)
    # Brute-force fallback for the small synthetic grids used in the tests.
    ys, xs = np.nonzero(mask)
    Y, X = mask.shape
    gy, gx = np.mgrid[0:Y, 0:X]
    d = np.full((Y, X), np.inf)
    for py, px in zip(ys, xs):
        d = np.minimum(d, np.sqrt((gy - py) ** 2 + (gx - px) ** 2))
    return d


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Cells inside ``mask`` that touch a cell outside it (4-connectivity)."""
    if not mask.any() or mask.all():
        return np.zeros_like(mask)
    out = np.zeros_like(mask)
    out[:-1, :] |= mask[:-1, :] & ~mask[1:, :]
    out[1:, :] |= mask[1:, :] & ~mask[:-1, :]
    out[:, :-1] |= mask[:, :-1] & ~mask[:, 1:]
    out[:, 1:] |= mask[:, 1:] & ~mask[:, :-1]
    return out


def shadow_boundary_distance(pred_spl, gt_spl, freefield, dx_m: float = 1.0,
                             threshold_db: float = SHADOW_THR_DB) -> float:
    """Mean symmetric distance between predicted and reference shadow contours (m).

    Localisation metric for the ``threshold_db`` dB shadow: for every cell on
    the predicted contour take the distance to the nearest reference-contour
    cell and vice versa, then average the two directions. Unlike IoU it does not
    saturate when the shadow is the majority class, and it degrades smoothly and
    monotonically as a predicted shadow is displaced. NaN when either contour is
    empty (nothing to localise against).
    """
    p, g = shadow_masks(pred_spl, gt_spl, freefield, threshold_db)
    bp = _boundary(p); bg = _boundary(g)
    if not bp.any() or not bg.any():
        return NAN
    d_to_g = _edt(bg)[bp]
    d_to_p = _edt(bp)[bg]
    return float(0.5 * (d_to_g.mean() + d_to_p.mean()) * float(dx_m))


def wind_direction_score(pred_delta, gt_delta, sig_db: float = 0.5) -> float:
    """Signed correlation between predicted and reference wind modulation.

    Evaluated over cells where the reference wind effect is significant
    (|delta| >= sig_db). Wind-blind baselines predict a constant delta and
    score 0, which is the honest "no wind awareness" value; a model that
    reproduces the upwind-shadow / downwind-enhancement asymmetry scores
    positive (up to 1). Returns NaN when the reference has too few significant
    cells, so "metric undefined" is no longer conflated with "no skill".
    """
    pd = _to_np(pred_delta).ravel(); gd = _to_np(gt_delta).ravel()
    m = np.abs(gd) >= sig_db
    if int(m.sum()) < 16:
        return NAN
    pd = pd[m]; gd = gd[m]
    if gd.std() < 1e-6:
        return NAN
    if pd.std() < 1e-6:
        return 0.0  # constant prediction carries no directional information
    return float(np.clip(np.corrcoef(pd, gd)[0, 1], -1.0, 1.0))


def aggregate_acoustic_metrics(pairs: Iterable[dict]) -> dict[str, float]:
    """Aggregate per-case metrics into the ``summary.json`` schema.

    Each item must have keys ``pred_wind, gt_wind, pred_delta, gt_delta``.
    Optional: ``freefield`` (enables the diffraction-shadow columns), ``dx_m``
    (puts the boundary distance in metres rather than cells), and
    ``pred_band, gt_band`` for the per-band breakdown.
    """
    l2_list, max_list, band_list = [], [], []
    iou_list, iou_deep_list, bdist_list = [], [], []
    prev_list, wind_list, wrmse_list = [], [], []
    # shadow_iou_mean carries the occlusion IoU (absolute SPL vs the free field,
    # +SHADOW_THR_DB) when a free field is available and the legacy wind-delta
    # IoU (delta <= -1 dB) otherwise. The stamped threshold must say which.
    iou_from_freefield = False
    for item in pairs:
        l2_list.append(spl_l2(item["pred_wind"], item["gt_wind"]))
        max_list.append(max_spl_deviation(item["pred_wind"], item["gt_wind"]))
        wrmse_list.append(wind_delta_rmse(item["pred_delta"], item["gt_delta"]))
        if "freefield" in item:
            # Diffraction redesign: shadow localisation on the building
            # (occlusion) shadow, plus a signed wind-direction correlation.
            dx_m = float(item.get("dx_m", 1.0))
            iou_from_freefield = True
            iou_list.append(occlusion_shadow_iou(
                item["pred_wind"], item["gt_wind"], item["freefield"],
                SHADOW_THR_DB))
            iou_deep_list.append(occlusion_shadow_iou(
                item["pred_wind"], item["gt_wind"], item["freefield"],
                SHADOW_THR_DEEP_DB))
            bdist_list.append(shadow_boundary_distance(
                item["pred_wind"], item["gt_wind"], item["freefield"],
                dx_m=dx_m, threshold_db=SHADOW_THR_DB))
            prev_list.append(shadow_prevalence(
                item["gt_wind"], item["freefield"], SHADOW_THR_DB))
            wind_list.append(wind_direction_score(
                item["pred_delta"], item["gt_delta"]))
        else:
            iou_list.append(shadow_iou(item["pred_delta"], item["gt_delta"]))
        if "pred_band" in item and "gt_band" in item:
            band_list.append(band_l2(item["pred_band"], item["gt_band"]))
    if not l2_list:
        # Same unconditional key set as the populated branch below, so a
        # consumer keyed on spl_l2_db_std or shadow_iou_threshold_db does not
        # KeyError only on an empty split. The optional diffraction columns
        # (boundary distance, deep IoU, prevalence, wind direction, bands) stay
        # absent here exactly as they are absent without a free field.
        return {"spl_l2_db_mean": NAN, "spl_l2_db_std": NAN,
                "max_spl_deviation_db_mean": NAN,
                "max_spl_deviation_db_std": NAN,
                "wind_rmse_db_mean": NAN, "wind_rmse_db_std": NAN,
                "shadow_iou_mean": NAN, "shadow_iou_std": NAN,
                "shadow_iou_n_defined": 0,
                "shadow_iou_threshold_db": -1.0,
                "shadow_iou_is_occlusion": False,
                "n_test": 0}
    out = {
        "spl_l2_db_mean": _nanmean(l2_list),
        "spl_l2_db_std": _nanstd(l2_list),
        "max_spl_deviation_db_mean": _nanmean(max_list),
        "max_spl_deviation_db_std": _nanstd(max_list),
        "wind_rmse_db_mean": _nanmean(wrmse_list),
        "wind_rmse_db_std": _nanstd(wrmse_list),
        "shadow_iou_mean": _nanmean(iou_list),
        "shadow_iou_std": _nanstd(iou_list),
        "shadow_iou_n_defined": _n_finite(iou_list),
        "shadow_iou_threshold_db": SHADOW_THR_DB if iou_from_freefield else -1.0,
        "shadow_iou_is_occlusion": bool(iou_from_freefield),
        "n_test": int(len(l2_list)),
    }
    if bdist_list:
        out["shadow_boundary_dist_m_mean"] = _nanmean(bdist_list)
        out["shadow_boundary_dist_m_std"] = _nanstd(bdist_list)
        out["shadow_boundary_dist_n_defined"] = _n_finite(bdist_list)
    if iou_deep_list:
        out["shadow_iou_deep_mean"] = _nanmean(iou_deep_list)
        out["shadow_iou_deep_std"] = _nanstd(iou_deep_list)
        out["shadow_iou_deep_threshold_db"] = SHADOW_THR_DEEP_DB
    if prev_list:
        out["shadow_prevalence_gt_mean"] = _nanmean(prev_list)
    if wind_list:
        out["wind_dir_mean"] = _nanmean(wind_list)
        out["wind_dir_std"] = _nanstd(wind_list)
        out["wind_dir_n_defined"] = _n_finite(wind_list)
    if band_list:
        bands = np.stack(band_list)  # (N_sample, N_band)
        out["band_l2_mean"] = bands.mean(axis=0).tolist()
        out["band_l2_std"] = bands.std(axis=0).tolist()
    return out
