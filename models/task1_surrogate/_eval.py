"""Canonical Task 1 test-time evaluation block.

Every Task 1 baseline used to repeat the same four metric calls with its own
slicing, which is how the SSIM bug (G19), the missing fluid mask and the
un-synchronised GPU timings ended up in all eighteen of them at once. The whole
block now lives here so a metric definition can only be changed in one place.

Mask semantics, confirmed in ``data/laat_dataset.py`` (``mask = 1 - fluid``):
``mask == 1`` is a SOLID cell and ``mask == 0`` is a fluid cell. Every metric
below is restricted to the fluid cells when a mask is supplied.

Field spaces:
  - ``pred``/``tgt`` arrive in the space the model was trained in, which is
    z-scored whenever the dataset applied ``norm_stats``;
  - ``rel_l2``, ``slab_mae`` and ``spectrum_err`` keep that space so the numbers
    stay comparable with the ones already in the tables;
  - SSIM is de-normalised to m/s first, because G19 defines it on the velocity
    magnitude and because the SSIM stabiliser constants are only meaningful
    against a physical dynamic range.
"""
from __future__ import annotations

import contextlib
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from metrics.field_metrics import mae_slab, rel_l2, spectrum_log_l2, ssim_slices

# v2 corpus lattice. ``data/laat_dataset.py`` refuses to build a corpus whose
# cases disagree on these two numbers, so every Task 1 case is scored on the
# same vertical axis: level k is centred at ``LATTICE_Z0_M + k * LATTICE_DZ_M``
# and ``crop_z`` starts at 0 in all Task 1 configs, so index 0 really is z0.
LATTICE_Z0_M = 15.168
LATTICE_DZ_M = 40.1031

# z-index window of the near-ground slab MAE. Deliberately kept at the
# historical (1, 8) so the band the archived tables were computed on does not
# move underneath them. On the lattice above that is 55.3 m to 295.9 m, i.e.
# NOT the 50-200 m window the manuscript prose currently claims, and NOT the
# band Task 3 resolves from ``data/task3_sensors.SLAB_Z_M``. The physical
# extent is therefore emitted with every metric dict (``slab_z_range_m``) so a
# table or a reader can see the band rather than infer it from the name.
DEFAULT_SLAB = (1, 8)

# Secondary per-slice SSIM readout. It is the same window as the slab MAE, so
# the two secondary numbers describe one band; the ``canopy`` in the emitted
# key ``ssim_canopy`` is a historical label for "the band-restricted SSIM", not
# a claim that the band stops at the urban canopy. ``ssim_canopy_z_range_m``
# travels with it for exactly that reason.
DEFAULT_CANOPY = (1, 8)


def slab_range_m(z_window: tuple[int, int],
                 z0_m: float = LATTICE_Z0_M,
                 dz_m: float = LATTICE_DZ_M) -> list[float]:
    """Physical altitude span [lo, hi] in metres of a half-open z-index window.

    ``lo`` is the centre altitude of the first level inside the window and
    ``hi`` that of the last, matching how ``data/task3_sensors.altitudes``
    reads a level index.
    """
    k0, k1 = int(z_window[0]), int(z_window[1])
    if k1 <= k0:
        return [float("nan"), float("nan")]
    return [round(z0_m + k0 * dz_m, 3), round(z0_m + (k1 - 1) * dz_m, 3)]


def dataset_norm_stats(ds: Any) -> dict | None:
    """Return the norm_stats a LAATDataset actually applied, else None."""
    if ds is None:
        return None
    if not getattr(ds, "normalize", True):
        return None
    return getattr(ds, "norm_stats", None)


def _mean_std(norm_stats: dict | None, n_ch: int, ref: torch.Tensor):
    """Per-channel (mean, std) tensors shaped (n_ch, 1, 1, 1), or (None, None)."""
    if not norm_stats:
        return None, None
    mean = torch.as_tensor(norm_stats["mean"], dtype=ref.dtype, device=ref.device)
    std = torch.as_tensor(norm_stats["std"], dtype=ref.dtype, device=ref.device)
    return (mean[:n_ch].view(-1, 1, 1, 1),
            std[:n_ch].view(-1, 1, 1, 1).clamp_min(1e-6))


def denormalise(x: torch.Tensor, norm_stats: dict | None) -> torch.Tensor:
    """Undo the dataset z-scoring so the field is back in m/s."""
    mean, std = _mean_std(norm_stats, x.shape[0], x)
    if mean is None:
        return x
    return x * std + mean


def speed(x: torch.Tensor) -> torch.Tensor:
    """Velocity magnitude sqrt(u^2 + v^2 + w^2) of a (>=3, Z, Y, X) field."""
    return torch.sqrt((x[:3] ** 2).sum(dim=0))


def cuda_sync(device=None) -> None:
    """Synchronise the CUDA stream so a timed forward measures execution.

    Without this every GPU baseline times asynchronous kernel launches while
    the CPU baselines time real work, which is what made the inference-time
    column incomparable.
    """
    if torch.cuda.is_available():
        dev = device if (device is not None and torch.device(device).type == "cuda") else None
        torch.cuda.synchronize(dev)


@contextlib.contextmanager
def timed_forward(timings: list, device=None):
    """Time the enclosed forward pass and append the duration to ``timings``."""
    cuda_sync(device)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        cuda_sync(device)
        timings.append(time.perf_counter() - t0)


def device_tag(device=None) -> str:
    """Human-readable device label recorded next to the timings."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            return f"cuda:{torch.cuda.get_device_name(dev)}"
        except Exception:
            return "cuda"
    return "cpu"


def _is_scalar(v: Any) -> bool:
    """True for a value that averaging across test cases is meaningful for."""
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _last_timing(timings) -> float | None:
    if timings is None:
        return None
    if isinstance(timings, (int, float)):
        return float(timings)
    if isinstance(timings, Sequence) and len(timings) > 0:
        return float(timings[-1])
    return None


def evaluate_field(pred: torch.Tensor, tgt: torch.Tensor,
                   mask: torch.Tensor | None = None,
                   norm_stats: dict | None = None,
                   timings: Sequence[float] | float | None = None,
                   slab_z: tuple[int, int] = DEFAULT_SLAB,
                   canopy_z: tuple[int, int] = DEFAULT_CANOPY,
                   z0_m: float = LATTICE_Z0_M,
                   dz_m: float = LATTICE_DZ_M) -> dict[str, float]:
    """Full Task 1 metric dict for one test case.

    ``pred``/``tgt`` are (C >= 3, Z, Y, X); only the three velocity channels are
    scored. ``mask`` is the (Z, Y, X) solid mask (1 = solid). ``timings`` may be
    this case's forward time or the running list, whose last entry is used.
    """
    pred = pred.detach().float()
    tgt = tgt.detach().float()
    if pred.dim() != 4 or tgt.dim() != 4:
        raise ValueError("evaluate_field expects (C, Z, Y, X) fields")
    vp, vt = pred[:3], tgt[:3]
    if mask is not None:
        mask = mask.detach().to(vt.device)
        if mask.dim() == 4:  # tolerate a (1, Z, Y, X) channel axis
            mask = mask[0]

    z0, z1 = slab_z
    z1 = min(z1, vt.shape[1])

    out: dict[str, float] = {}
    out["rel_l2"] = float(rel_l2(vp, vt, mask=mask))
    out["slab_mae"] = float(mae_slab(vp, vt, z0, z1, mask=mask))
    out["spectrum_err"] = float(spectrum_log_l2(vp, vt, mask=mask))
    # The slab band travels with the metric it defines, so no table has to
    # guess which altitudes "slab MAE" covers.
    out["slab_z_idx"] = [int(z0), int(z1)]
    out["slab_z_range_m"] = slab_range_m((z0, z1), z0_m, dz_m)

    # de-normalise once: SSIM, the physical companions and the nulls all need
    # the m/s fields, and these tensors are large enough to be worth reusing
    phys_p = denormalise(vp, norm_stats)
    phys_t = denormalise(vt, norm_stats)

    # --- G19 SSIM: magnitude in m/s, per slice, per-case dynamic range
    mag_p = speed(phys_p)
    mag_t = speed(phys_t)
    if mask is not None:
        fluid = (mask == 0)
        ref = mag_t[fluid]
        if ref.numel() == 0:
            ref = mag_t
    else:
        ref = mag_t
    data_range = float(ref.max() - ref.min())
    per_slice = ssim_slices(mag_p, mag_t, mask=mask, data_range=data_range)
    out["ssim"] = float(torch.nanmean(per_slice))
    cz0, cz1 = canopy_z
    cz1 = min(cz1, per_slice.shape[0])
    if cz1 > cz0:
        out["ssim_canopy"] = float(torch.nanmean(per_slice[cz0:cz1]))
        out["ssim_canopy_z_idx"] = [int(cz0), int(cz1)]
        out["ssim_canopy_z_range_m"] = slab_range_m((cz0, cz1), z0_m, dz_m)
    out["ssim_data_range_ms"] = data_range

    # --- physical-unit companions, so the tables can quote m/s as well
    out["rel_l2_phys"] = float(rel_l2(phys_p, phys_t, mask=mask))
    out["slab_mae_ms"] = float(mae_slab(phys_p, phys_t, z0, z1, mask=mask))

    # --- trivial references (T1-07): no Task 1 table had a null row, so the
    # reader could not see which baselines fail to beat "predict nothing" or
    # "predict the corpus mean". In z-scored space a zero prediction *is* the
    # corpus-mean predictor, hence the two distinct nulls below. Both are built
    # as broadcast views rather than materialised fields.
    mean_c, std_c = _mean_std(norm_stats, vt.shape[0], vt)
    zeros = torch.zeros((), device=vt.device, dtype=vt.dtype).expand_as(vt)
    if mean_c is None:
        zero_fed = zeros          # no normalisation: the two nulls coincide
        mean_phys = zeros
    else:
        zero_fed = (-mean_c / std_c).expand_as(vt)  # still air, in the fed space
        mean_phys = mean_c.expand_as(vt)            # corpus mean, in m/s
    out["rel_l2_zero_baseline"] = float(rel_l2(zero_fed, vt, mask=mask))
    out["rel_l2_mean_baseline"] = float(rel_l2(zeros, vt, mask=mask))
    out["rel_l2_zero_baseline_phys"] = float(rel_l2(zeros, phys_t, mask=mask))
    out["rel_l2_mean_baseline_phys"] = float(rel_l2(mean_phys, phys_t, mask=mask))

    out["fluid_fraction"] = float((mask == 0).float().mean()) if mask is not None else 1.0

    dt = _last_timing(timings)
    if dt is not None:
        out["inference_time_s"] = dt
    return out


def summarise_field_metrics(records: Iterable[dict[str, float]],
                            timings: Sequence[float] | None = None,
                            device=None,
                            extra: dict | None = None) -> dict:
    """Collapse per-case metric dicts into the summary.json block.

    Emits ``<key>_mean`` and ``<key>_std`` for every scalar metric present, so
    the historical keys (rel_l2_mean, ssim_mean, slab_mae_mean,
    spectrum_err_mean, inference_time_mean_s) keep their names and the
    aggregator keeps working.

    Non-scalar entries (the band descriptors ``slab_z_idx`` /
    ``slab_z_range_m`` and friends) are provenance, not measurements: they are
    carried through under their own name, unaveraged, so ``slab_z_range_m``
    reaches summary.json as the band and not as a meaningless mean.
    """
    records = list(records)
    summary: dict[str, Any] = {}
    keys: list[str] = []
    for r in records:
        for k in r:
            if k not in keys:
                keys.append(k)
    for k in keys:
        # the per-case forward time is summarised from `timings` below, under
        # its historical key; skip it here so the two cannot disagree
        if k == "inference_time_s" and timings is not None:
            continue
        raw = [r[k] for r in records if k in r]
        if raw and not all(_is_scalar(v) for v in raw):
            first = raw[0]
            # every case should agree; if one does not, say so rather than
            # picking a winner
            summary[k] = first if all(v == first for v in raw) else raw
            continue
        vals = np.asarray(raw, dtype="float64")
        if vals.size == 0 or not np.isfinite(vals).any():
            summary[f"{k}_mean"] = float("nan")
            summary[f"{k}_std"] = float("nan")
            continue
        summary[f"{k}_mean"] = float(np.nanmean(vals))
        summary[f"{k}_std"] = float(np.nanstd(vals))
    if timings is not None and len(timings) > 0:
        t = np.asarray(list(timings), dtype="float64")
        summary["inference_time_mean_s"] = float(t.mean())
        summary["inference_time_std_s"] = float(t.std())
        # T1-09 also asked for a warm-up. The first test case pays for lazy CUDA
        # context creation, cuDNN/cuFFT plan autotuning and weight paging, which
        # on a short test split is large enough to dominate the mean. Dropping
        # that first case is the same measurement a warm-up iteration would give
        # without spending an extra forward pass per baseline, and it keeps the
        # historical key above untouched so nothing downstream shifts silently.
        if t.size >= 2:
            summary["inference_time_warm_mean_s"] = float(t[1:].mean())
            summary["inference_time_warm_std_s"] = float(t[1:].std())
        else:
            summary["inference_time_warm_mean_s"] = float(t.mean())
            summary["inference_time_warm_std_s"] = float("nan")
    elif "inference_time_s_mean" in summary:
        summary["inference_time_mean_s"] = summary.pop("inference_time_s_mean")
        summary["inference_time_std_s"] = summary.pop("inference_time_s_std")
    summary["eval_device"] = device_tag(device)
    if extra:
        summary.update(extra)
    return summary
