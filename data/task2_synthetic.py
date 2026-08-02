"""Task 2 synthetic-trajectory generator (Trajectory Risk Assessment).

For each LAAT NetCDF case, sample ``n_per_case`` random UAM corridor
trajectories through the 3D wind field, interpolate wind/turbulence along the
waypoints, and run a closed-form quadrotor disturbance model to produce a
single continuous risk score $R \\in [0, 1]$ per trajectory.

T2 redefinition (2026-05-06): the task emits ONLY the continuous risk score.
The binary safety label that earlier releases also stored has been removed,
because thresholding $R$ at 0.5 is equivalent and the dual output created two
diverging evaluation surfaces. Tree-based classifier baselines now derive the
binary target inline at training time. The earlier MIN_POS_RATE/MAX_POS_RATE
forced rebalancing has also been removed: it artificially saturated test
distributions and made AUC-ROC numbers untrustworthy. The honest per-case
positive rate is now reported in the per-case payload.

T2 reconstruction (2026-07-26, decision G12): the earlier release computed
the risk label AND the model-visible along-path features from the same
field samples, so ``horiz.max()`` / ``tke.max()`` in the tree baselines
were the label's exact sufficient statistics (AUC-ROC ~ 1.000 by leakage).
The pipeline now separates the two paths:

  (a) LABEL PATH  -- ``risk_score`` (and the diagnostic ``gust_sigma``) is
      computed from the 10 m full-resolution LBM-LES field interpolated
      along the trajectory. These full-resolution samples are consumed by
      ``_risk_model`` and then DISCARDED; they are never written to the
      payload.
  (b) FEATURE PATH -- everything a model may see (``wind_along_path``,
      ``tke_along_path``, ``shear``, ``field_volume``) is derived from a
      40 m block-averaged copy of the same field corrupted with additive
      Gaussian observation noise. No payload key stores the label's
      sufficient statistics.

T2-03 correction (2026-07-29): the observation noise used to be scaled by a
per-channel standard deviation taken over the WHOLE coarse volume, solid
(zero-filled) cells included. That statistic is dominated by the still air
inside the built form, so the noise it produced was small exactly where it
had to bite: in the strong-wind cells that set the corridor-maximum label.
The measured consequence was that a model seeing only the 40 m observation
recovered the 10 m label to within ~0.005. The noise std is now proportional
to the LOCAL wind magnitude of each coarse cell (OBS_NOISE_FRAC x |U_local|,
floored by an instrument noise floor), so a 14 m/s cell carries ~2.8 m/s of
observation error while a sheltered cell carries almost none.

Note also that the label is a maximum over a ~20 km corridor, not a sub-grid
quantity, so 4x block averaging alone does NOT destroy it. Task 2's binary
AUC should be read as a sanity check, not as a discrimination result; the
discriminative content lives in the within-inflow-slot metrics that
``models/task2_risk/_common.report`` now reports first.

Output: one ``task2_trajectories.pt`` file per case with keys
    waypoints      : (N_traj, 20, 3)   [m]
    wind_along_path: (N_traj, 20, 3)   [m/s]  OBSERVED (40 m + noise) wind
    tke_along_path : (N_traj, 20)      [m^2/s^2] OBSERVED (40 m + noise) TKE
    shear          : (N_traj, 19)      [1/s]   |dU/ds| from OBSERVED wind
    field_volume   : (4, Z', Y', X')   OBSERVED coarse field (for B2n/B2u3)
    risk_score     : (N_traj,)         [0, 1)  s / (1 + s), full-res label
    severity       : (N_traj,)         [-]     raw worst exceedance ratio s;
                                       s >= 1 means an operational limit is
                                       actually crossed. Persisted so the
                                       binary operating point can be changed
                                       without regenerating. NOT model-visible
    gust_sigma     : (N_traj,)         [m/s]   label-side sigma_u; dataset-
                                       internal diagnostic, NOT model-visible
    pos_rate_at_05 : ()                fraction of risk_score >= 0.5 in this
                                       case, equivalently severity >= 1
    label_source / feature_source / feature_factor / obs_noise_frac : provenance
    city           : str
    case_id        : str  (index-level id, e.g. u09_ANG_90_avg)

Used by ``data/task2_dataset.py`` and every ``models/task2_risk/b2*`` baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xarray as xr

# --- physical / risk constants ----------------------------------------------
GRAVITY = 9.81
VEHICLE_MASS_KG = 1200.0          # eVTOL class
REF_VELOCITY = 25.0               # cruise airspeed [m/s]
# Threshold parameters for the closed-form quadrotor disturbance model.
# These determine the shape of the continuous risk score; they do NOT enforce
# any per-case positive-rate balance (the previous MIN_POS_RATE / MAX_POS_RATE
# rebalancing has been removed in the T2 redefinition).
# UAM operational wind / gust thresholds used to derive the Task 2
# ground-truth risk label. The numerical values are drawn from
# publicly-disclosed eVTOL operational limits and the historical
# airworthiness gust-design criterion, not from a closed-form synthetic
# distribution:
#
#   - 7.6 m/s sustained-wind limit: matches the 17 mph operational
#     threshold widely quoted in UAM operations literature
#     (Vascik and Hansman, "Constraint Identification in On-Demand
#     Mobility for Aviation," Transportation Research Record, 2018).
#   - 7.62 m/s peak gust: the 25 ft/s discrete gust velocity used as the
#     design gust criterion in FAR Part 23 §23.341 and FAR Part 25 §25.341
#     for general aviation and transport-category aircraft.
#   - 12.0 m/s ground-ops limit: matches publicly-disclosed wind
#     tolerances for current eVTOL prototypes (e.g., the EHang 216 and
#     Volocopter VC-series specifications).
#
# These are *operational* thresholds, not a unique regulator-issued limit
# for autonomous urban eVTOL aircraft (which is still under active
# rule-making). The risk label should be read as a calibrated proxy for
# UAM operational unsafety, not as an FAA/EASA certification predictor.
SUSTAINED_OPERATIONAL_MPS = 7.6   # 17 mph UAM operational threshold
GUST_DESIGN_MPS           = 7.62  # 25 ft/s FAR Part 23/25 design gust
GROUND_OPS_MPS            = 12.0  # eVTOL ground-ops limit; numerically inert
                                  # in the label, see _risk_model's docstring
# Backwards-compatible aliases for any caller that imported the previous
# (and wrongly named) regulatory constants:
PART107_SUSTAINED_MPS = SUSTAINED_OPERATIONAL_MPS
SCVTOL_GUST_MPS       = GUST_DESIGN_MPS
ASTM_F3120_OPS_MPS    = GROUND_OPS_MPS
# Legacy synthetic threshold constants (still used by feature-engineering
# baselines that consume the raw composite score; the GT is regulatory).
ATTITUDE_BREACH_DEG = 6.0
CONTROL_SAT_MARGIN = 0.20
ENERGY_BREACH_FACTOR = 0.90
GUST_CRITERION = 1.0
# Default decision threshold used by classifier-style baselines to derive a
# binary {0, 1} target inline from risk_score. Not stored in the payload.
DEFAULT_BINARY_THRESHOLD = 0.5
DZ_DEFAULT = 40.0                 # legacy 4x-downsampled cache spacing (pre-G12)
DX_DEFAULT = 20.0                 # legacy 4x-downsampled cache spacing (pre-G12)
DEFAULT_N_PER_CASE = 500
DEFAULT_WAYPOINTS = 20
# --- G12 observation model ---------------------------------------------------
# The generator now expects the *full-resolution* (10 m) NetCDF as input; the
# label is computed on that grid, while models only ever see a 40 m
# block-averaged + noise-corrupted observation of it.
DX_FULLRES = 10.0                 # fallback full-res spacing [m] when the nc has no attr
DZ_FULLRES = 10.0                 # fallback full-res vertical spacing [m]
OBS_TARGET_M = 40.0               # G12 model-visible observation spacing target
FEATURE_FACTOR = 4                # 10 m -> 40 m block average, feature path
OBS_NOISE_FRAC = 0.20             # Gaussian obs-noise std as a fraction of the
                                  # LOCAL wind magnitude of each coarse cell
                                  # (T2-03; the previous per-channel domain std
                                  # was dominated by zero-filled solid cells)
# Instrument noise floor. Without it the noise vanishes inside the built form,
# where |U_local| -> 0, and a model could read "exactly zero scatter" as a
# free indicator of a sheltered cell. The floor is a small absolute value, not
# a domain statistic, so it stays independent of the case.
OBS_NOISE_FLOOR_MPS = 0.10        # [m/s]     velocity-channel noise floor
OBS_NOISE_FLOOR_TKE = 0.01        # [m^2/s^2] TKE-channel noise floor
# Provenance tag written into every payload. Bumped whenever the observation
# model changes, so data/task2_dataset.py can refuse stale payloads instead of
# silently scoring against a different observation process.
FEATURE_SOURCE_TAG = "obs40m_noisy_localmag"


def _trilinear(field: np.ndarray, zg: float, yg: float, xg: float) -> np.ndarray:
    """Sample a (C, Z, Y, X) field at a continuous (zg, yg, xg) grid index.

    Clamps to valid domain; returns a length-C vector.
    """
    C, Z, Y, X = field.shape
    zg = float(np.clip(zg, 0.0, max(Z - 2, 0) + 0.999999))
    yg = float(np.clip(yg, 0.0, max(Y - 2, 0) + 0.999999))
    xg = float(np.clip(xg, 0.0, max(X - 2, 0) + 0.999999))
    z0 = min(max(int(zg), 0), Z - 2) if Z > 1 else 0
    y0 = min(max(int(yg), 0), Y - 2) if Y > 1 else 0
    x0 = min(max(int(xg), 0), X - 2) if X > 1 else 0
    dz, dy, dx = zg - z0, yg - y0, xg - x0
    c00 = field[:, z0, y0, x0]     * (1 - dx) + field[:, z0, y0, x0 + 1] * dx
    c01 = field[:, z0, y0 + 1, x0] * (1 - dx) + field[:, z0, y0 + 1, x0 + 1] * dx
    c10 = field[:, z0 + 1, y0, x0] * (1 - dx) + field[:, z0 + 1, y0, x0 + 1] * dx
    c11 = field[:, z0 + 1, y0 + 1, x0] * (1 - dx) + field[:, z0 + 1, y0 + 1, x0 + 1] * dx
    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy
    return c0 * (1 - dz) + c1 * dz


def _sample_trajectory(rng: np.random.Generator, domain_m: tuple[float, float, float]) -> np.ndarray:
    """Piecewise-linear 20-waypoint corridor with random curvature.

    Returns (20, 3) waypoints in metres within the domain.
    """
    Lx, Ly, Lz = domain_m
    # Start/end anchors on opposite halves
    start_xy = rng.uniform([0.05 * Lx, 0.05 * Ly], [0.4 * Lx, 0.95 * Ly])
    end_xy = rng.uniform([0.6 * Lx, 0.05 * Ly], [0.95 * Lx, 0.95 * Ly])
    start_z = rng.uniform(50.0, 150.0)
    end_z = rng.uniform(50.0, 150.0)
    # Interpolation parameter
    ts = np.linspace(0.0, 1.0, DEFAULT_WAYPOINTS)
    # Base straight line
    base = np.zeros((DEFAULT_WAYPOINTS, 3), dtype=np.float32)
    base[:, 0] = start_xy[0] * (1 - ts) + end_xy[0] * ts
    base[:, 1] = start_xy[1] * (1 - ts) + end_xy[1] * ts
    base[:, 2] = start_z * (1 - ts) + end_z * ts
    # Random curvature perturbation via 2 control offsets in normal plane
    n_lat = rng.uniform(-0.15, 0.15) * math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])
    dx = end_xy[0] - start_xy[0]; dy = end_xy[1] - start_xy[1]
    norm = max(math.hypot(dx, dy), 1e-3)
    nx, ny = -dy / norm, dx / norm
    bump = np.sin(np.pi * ts) * n_lat
    base[:, 0] += bump * nx
    base[:, 1] += bump * ny
    base[:, 2] += np.sin(np.pi * ts) * rng.uniform(-15.0, 15.0)
    # Clip to domain
    base[:, 0] = np.clip(base[:, 0], 0.0, Lx - 1e-3)
    base[:, 1] = np.clip(base[:, 1], 0.0, Ly - 1e-3)
    base[:, 2] = np.clip(base[:, 2], 5.0, min(200.0, Lz - 1e-3))
    return base


def _along_path_wind(field: np.ndarray, waypoints_m: np.ndarray,
                     dx: float, dz: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate (u,v,w,tke) at each waypoint. waypoints_m in metres.

    Returns (20, 3) wind vectors and (20,) tke values.
    """
    wind = np.zeros((DEFAULT_WAYPOINTS, 3), dtype=np.float32)
    tke = np.zeros(DEFAULT_WAYPOINTS, dtype=np.float32)
    C = field.shape[0]
    for k, (xm, ym, zm) in enumerate(waypoints_m):
        xg = xm / dx; yg = ym / dx; zg = zm / dz
        v = _trilinear(field, zg, yg, xg)
        wind[k, 0] = v[0]; wind[k, 1] = v[1]; wind[k, 2] = v[2]
        tke[k] = float(v[3]) if C >= 4 else 0.0
    return wind, tke


def _shear(wind: np.ndarray, waypoints: np.ndarray) -> np.ndarray:
    """|dU/ds| between consecutive waypoints, units 1/s."""
    ds = np.linalg.norm(np.diff(waypoints, axis=0), axis=1) + 1e-3
    dU = np.linalg.norm(np.diff(wind, axis=0), axis=1)
    return (dU / ds).astype(np.float32)


def _block_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    """Block-average the trailing 3 dims by ``factor`` (crop remainder).

    Same convention as ``data/vtk2nc_downsampled._block_mean``.
    """
    lead = arr.shape[:-3]
    Z, Y, X = arr.shape[-3:]
    nz, ny, nx = max(Z // factor, 1), max(Y // factor, 1), max(X // factor, 1)
    c = arr[..., : nz * factor, : ny * factor, : nx * factor]
    c = c.reshape(*lead, nz, factor, ny, factor, nx, factor)
    return c.mean(axis=(-5, -3, -1))


def _observe_field(field_hr: np.ndarray, factor: int, noise_frac: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Model-visible observation of the full-resolution field (G12 step b).

    (1) ``factor``x block average (10 m -> 40 m by default) coarsens the
        field, and
    (2) additive Gaussian noise emulates sensor / retrieval error.

    The noise is HETEROSCEDASTIC in the local wind magnitude (T2-03): the
    std of each velocity channel at a coarse cell is
    ``noise_frac * max(|U_local|, OBS_NOISE_FLOOR_MPS)`` and the TKE channel
    uses ``noise_frac * max(tke_local, OBS_NOISE_FLOOR_TKE)``. The previous
    version scaled the noise by a per-channel std taken over the whole coarse
    volume; because the volume is mostly zero-filled solid cells, that
    statistic was far smaller than the wind speeds along an exposed corridor,
    so the strong-wind cells that set the corridor-maximum label were left
    almost noise free. Making the error proportional to the signal is also
    the honest sensor model: anemometry and remote-sensing retrieval error
    both grow with wind speed.

    Block averaging on its own does NOT hide the label: the label is a
    maximum over a corridor several kilometres long, not a sub-grid extreme.
    The observation noise is what makes the 40 m view genuinely lossy.

    TKE (channel 3) is clipped at zero to stay physical. Registration: the
    coarse sample at grid index g represents the mean over full-res cells
    [g*factor, (g+1)*factor); the ~half-cell centre offset is deliberately
    left in as part of the observation error model.
    """
    coarse = _block_mean(field_hr, factor).astype("float32")
    n_ch = coarse.shape[0]
    n_vel = min(3, n_ch)
    # |U_local| from whatever velocity channels exist (u, v, w).
    mag = np.sqrt(np.sum(coarse[:n_vel] ** 2, axis=0)).astype("float32")
    # zeros, not empty: any channel beyond (u, v, w, tke) is left un-noised
    # rather than scaled by uninitialised memory.
    scale = np.zeros_like(coarse)
    vel_scale = float(noise_frac) * np.maximum(mag, OBS_NOISE_FLOOR_MPS)
    for c in range(n_vel):
        scale[c] = vel_scale
    if n_ch >= 4:
        scale[3] = float(noise_frac) * np.maximum(coarse[3], OBS_NOISE_FLOOR_TKE)
    noisy = coarse + rng.normal(0.0, 1.0, coarse.shape).astype("float32") * scale
    if n_ch >= 4:
        noisy[3] = np.clip(noisy[3], 0.0, None)   # TKE >= 0
    return noisy


def _risk_model(wind: np.ndarray, tke: np.ndarray) -> tuple[float, float, float]:
    """Operational-threshold UAM risk score for a candidate trajectory.

    Takes only ``wind`` and ``tke``. The earlier signature also accepted
    ``shear`` and ``waypoints`` and used neither, which made the stored
    ``shear`` feature look like a label ingredient when it is not.

    The label encodes the severity with which the trajectory's wind
    exposure crosses the operational thresholds drawn from publicly-
    disclosed eVTOL limits and the historical airworthiness gust-design
    criterion (see module-level constants for sources):

      - 7.6 m/s sustained-wind operational threshold (17 mph UAM limit)
      - 7.62 m/s peak gust (FAR Part 23/25 §x.341 25 ft/s design gust)
      - 12.0 m/s ground-ops limit (eVTOL prototype envelope)

    ``severity`` is the worst (largest) of the corresponding exceedance
    ratios, so ``severity >= 1`` means the trajectory actually violates at
    least one operational limit. It is returned raw and stored in the
    payload.

    INERTNESS OF THE GROUND-OPS TERM (T2-10b). This is the only place the
    arithmetic is stated. ``r_ops = max_horiz / 12.0`` and ``r_sustained =
    max_horiz / 7.6`` share a numerator, and 12.0 > 7.6, so
    ``r_ops = (7.6 / 12.0) * r_sustained = 0.633 * r_sustained < r_sustained``
    for every ``max_horiz > 0`` and ``r_ops`` can never win the ``max()``
    below. The realised label is therefore the worse of TWO criteria,
    sustained wind and gust; the ground-ops term is retained because the
    constant documents the operational envelope this task models, but it is
    numerically inert and no text may describe the label as a worst-of-three.

    ``risk = severity / (1 + severity)`` maps it into [0, 1) monotonically
    with ``risk = 0.5`` exactly at ``severity = 1``, i.e. the binary label
    at the 0.5 operating point is "crosses an operational limit" and needs
    no tuned constant. The previous mapping, ``clip(severity / 1.4, 0, 1)``,
    put the 0.5 point at 70 percent of the threshold and hard-saturated at
    1.4x, which pinned 37.6 percent of the corpus at exactly 1.0 and left
    the strongest inflow slot with a constant label and no regression
    signal at all. Because raw ``severity`` is now persisted, any future
    change of operating point is a reporting decision and does not require
    regenerating the payloads.

    Mapping risk to specific FAA / EASA / CAAC airworthiness rules for
    autonomous urban eVTOL aircraft is left to operator-side validation
    once those rules are finalised.
    """
    horiz = np.linalg.norm(wind[:, :2], axis=1)
    max_horiz = float(horiz.max())                          # m/s sustained
    sigma_u = math.sqrt(max(2.0 / 3.0 * float(tke.max()), 0.0)) if tke.size else 0.0
    peak_gust = 2.0 * sigma_u                                # 2-sigma proxy

    # Operational exceedance ratios. r_ops is numerically inert; the docstring
    # above is the single place that arithmetic is stated.
    r_sustained = max_horiz / max(SUSTAINED_OPERATIONAL_MPS, 1e-3)
    r_gust      = peak_gust  / max(GUST_DESIGN_MPS,           1e-3)
    r_ops       = max_horiz / max(GROUND_OPS_MPS,             1e-3)

    severity = max(r_sustained, r_gust, r_ops)
    # Saturation-free squash: risk = 0.5 exactly at severity = 1 (the
    # operational limit itself), strictly increasing, asymptotic to 1.
    risk = float(severity / (1.0 + severity))
    return risk, float(sigma_u), float(severity)


def generate_for_case(nc_path: Path, out_path: Path, n_per_case: int = DEFAULT_N_PER_CASE,
                      seed: int = 0, dx: float | None = None, dz: float | None = None,
                      feature_factor: int | None = None,
                      obs_noise_frac: float = OBS_NOISE_FRAC,
                      case_id: str = "") -> dict:
    """G12: ``nc_path`` must now be the FULL-RESOLUTION (10 m) NetCDF.

    ``dx``/``dz`` describe the full-resolution grid; the model-visible
    observation grid is ``dx * feature_factor`` (40 m by default).

    ``case_id`` must be the index-level id (e.g. ``u09_ANG_90_avg``). It
    cannot be derived from ``nc_path.stem``: the archival tree stores the
    inflow slot as a parent directory, so the stem is only ``ANG_90_avg``
    and the 143 cases collapse onto 16 non-unique ids.
    """
    if out_path.exists():
        # Resume. Regenerating the 143-case corpus reads ~1.7 TB of archival
        # NetCDF and takes about 6.5 h, so an interruption must not restart it
        # from zero. Payloads are written atomically (tmp + os.replace) below,
        # so a file that exists here is always complete; anything unreadable is
        # treated as absent and regenerated.
        try:
            done = torch.load(out_path, map_location="cpu", weights_only=False)
            sev = done.get("severity")
            return {
                "case_id": done.get("case_id", case_id or nc_path.stem),
                "n_traj": int(done["waypoints"].shape[0]),
                "pos_rate_at_05": float(done.get("pos_rate_at_05", float("nan"))),
                "severity_median": (float(np.median(sev.numpy()))
                                    if sev is not None else float("nan")),
                "out": str(out_path),
                "resumed": True,
            }
        except Exception:
            out_path.unlink(missing_ok=True)

    rng = np.random.default_rng(seed)
    with xr.open_dataset(nc_path) as ds:
        def _read(*names: str) -> np.ndarray:
            # Legacy vtk2nc files store u_avg_u/... with zeros in solid cells;
            # the int16 archival nc stores u/v/w with NaN (fill value) there.
            for n in names:
                if n in ds:
                    return np.nan_to_num(ds[n].values.astype("float32"), copy=False)
            raise KeyError(f"none of {names} found in {nc_path}")

        u = _read("u_avg_u", "u")
        v = _read("u_avg_v", "v")
        w = _read("u_avg_w", "w")
        tke = _read("tke") if "tke" in ds else np.zeros_like(u)
        city = str(ds.attrs.get("city", nc_path.parent.name))
        attr_dx = float(ds.attrs.get("grid_spacing_m", 0.0) or 0.0)
    field_hr = np.stack([u, v, w, tke], axis=0)  # (4, Z, Y, X) @ full res
    # Per-case resolution. The corpora are NOT one spacing: Shanghai archival
    # nc are 10.03 m, Hong Kong 7.73 m. A global dx therefore mis-scales every
    # corridor length and altitude for one of the cities, so the spacing comes
    # from each file's own grid_spacing_m unless the caller pins it. The
    # observation factor follows so the model-visible field stays as close to
    # the G12 40 m target as the integer block size allows.
    if dx is None:
        dx = attr_dx if attr_dx > 0.0 else DX_FULLRES
    if dz is None:
        dz = dx  # archival corpora are isotropic (single grid_spacing_m attr)
    if feature_factor is None:
        feature_factor = max(1, int(round(OBS_TARGET_M / dx)))
    Z, Y, X = field_hr.shape[1:]
    domain_m = (X * dx, Y * dx, Z * dz)

    # (b) Model-visible observed field: 40 m block average + Gaussian noise.
    field_obs = _observe_field(field_hr, feature_factor, obs_noise_frac, rng)
    dx_obs, dz_obs = dx * feature_factor, dz * feature_factor

    all_wp = np.zeros((n_per_case, DEFAULT_WAYPOINTS, 3), dtype=np.float32)
    all_wind = np.zeros((n_per_case, DEFAULT_WAYPOINTS, 3), dtype=np.float32)
    all_tke = np.zeros((n_per_case, DEFAULT_WAYPOINTS), dtype=np.float32)
    all_shear = np.zeros((n_per_case, DEFAULT_WAYPOINTS - 1), dtype=np.float32)
    risks = np.zeros(n_per_case, dtype=np.float32)
    sigmas = np.zeros(n_per_case, dtype=np.float32)
    severities = np.zeros(n_per_case, dtype=np.float32)

    for i in range(n_per_case):
        wp = _sample_trajectory(rng, domain_m)
        # (a) LABEL PATH: full-resolution samples, consumed by _risk_model
        # and then discarded. They are NEVER stored in the payload.
        wind_hr, tke_hr = _along_path_wind(field_hr, wp, dx, dz)
        risk, sigma, severity = _risk_model(wind_hr, tke_hr)
        # (b) FEATURE PATH: observed (coarse + noisy) samples, stored for
        # every baseline. horiz.max()/tke.max() of THESE arrays are noisy
        # proxies, not the label's sufficient statistics.
        wind_obs, tke_obs = _along_path_wind(field_obs, wp, dx_obs, dz_obs)
        shear_obs = _shear(wind_obs, wp)
        all_wp[i] = wp
        all_wind[i] = wind_obs
        all_tke[i] = tke_obs
        all_shear[i] = shear_obs
        risks[i] = risk
        sigmas[i] = sigma
        severities[i] = severity

    pos_rate_at_05 = float((risks >= DEFAULT_BINARY_THRESHOLD).mean())

    payload = {
        "waypoints": torch.from_numpy(all_wp),
        "wind_along_path": torch.from_numpy(all_wind),
        "tke_along_path": torch.from_numpy(all_tke),
        "shear": torch.from_numpy(all_shear),
        # Observed coarse field volume for the field-conditioned baselines
        # (B2n / B2u3); previously they silently fell back to zeros.
        "field_volume": torch.from_numpy(field_obs),
        "risk_score": torch.from_numpy(risks),
        # Label-side diagnostics. NOT exposed through __getitem__ or
        # stacked_arrays, i.e. not model-visible. ``severity`` is the raw
        # (unsquashed, unclipped) worst exceedance ratio, persisted so the
        # binary operating point can be moved without a 6.5 h regeneration.
        "gust_sigma": torch.from_numpy(sigmas),
        "severity": torch.from_numpy(severities),
        "pos_rate_at_05": float(pos_rate_at_05),
        "label_source": "fullres_10m_along_path",
        "feature_source": FEATURE_SOURCE_TAG,
        "feature_factor": int(feature_factor),
        "obs_noise_frac": float(obs_noise_frac),
        "obs_noise_model": "local_magnitude",
        "obs_noise_floor_mps": float(OBS_NOISE_FLOOR_MPS),
        "obs_noise_floor_tke": float(OBS_NOISE_FLOOR_TKE),
        "dx_fullres": float(dx),
        "dz_fullres": float(dz),
        "city": city,
        "case_id": case_id or nc_path.stem,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)   # atomic: no half-written payload is ever visible
    return {
        "case_id": case_id or nc_path.stem,
        "n_traj": int(n_per_case),
        "pos_rate_at_05": float(pos_rate_at_05),
        "severity_median": float(np.median(severities)),
        "out": str(out_path),
    }


def generate_from_index(index_path: Path, out_root: Path,
                        n_per_case: int = DEFAULT_N_PER_CASE,
                        seed: int = 0,
                        dx: float | None = None,
                        dz: float | None = None,
                        feature_factor: int | None = None,
                        obs_noise_frac: float = OBS_NOISE_FRAC,
                        shard_index: int = 0,
                        shard_count: int = 1) -> list[dict]:
    """G12: the index must reference FULL-RESOLUTION (10 m) NetCDF paths,
    e.g. via ``entry["path_fullres"]`` (preferred) or ``entry["path"]``.

    Sharding: one full-resolution case holds 30 to 70 GB in flight, so a
    process pool would OOM the box; instead K independent INSTANCES take
    interleaved subsets (``j % shard_count == shard_index``). ``case_seed``
    depends only on the absolute index position, so shard layout cannot
    change any payload. Shards skip the manifest; run one final unsharded
    pass (everything resumes) to assemble it."""
    with index_path.open() as f:
        idx = json.load(f)
    results = []
    for j, entry in enumerate(idx["cases"]):
        if j % max(1, shard_count) != shard_index:
            continue
        case_seed = seed * 10_000 + j
        nc = Path(entry.get("path_fullres", entry["path"]))
        out_path = out_root / entry["city"] / f"{entry.get('case_id', nc.stem)}.pt"
        info = generate_for_case(
            nc, out_path,
            n_per_case=n_per_case, seed=case_seed, dx=dx, dz=dz,
            feature_factor=feature_factor, obs_noise_frac=obs_noise_frac,
            case_id=str(entry.get("case_id", "")),
        )
        info["city"] = entry["city"]
        info["nc_path"] = str(nc)
        # Carry the physical case descriptors through so the IE split can hold
        # out inflow directions (identically to data/splits.py) and so metrics
        # can be stratified by inflow speed slot.
        for k in ("wind_direction", "wind_speed", "scenario", "slot"):
            if k in entry:
                info[k] = entry[k]
        results.append(info)
    if shard_count > 1:
        print(f"[shard {shard_index}/{shard_count}] {len(results)} cases done; "
              f"manifest deferred to the unsharded assembly pass", flush=True)
        return results
    manifest = out_root / "task2_manifest.json"
    manifest.write_text(json.dumps({"cases": results,
                                    "n_per_case": n_per_case,
                                    "seed": seed,
                                    "label_source": "fullres_along_path_per_case_spacing",
                                    "feature_source": FEATURE_SOURCE_TAG,
                                    "dx_fullres": dx, "dz_fullres": dz,
                                    "dx_policy": "per-case grid_spacing_m attr unless --dx pins it",
                                    "feature_factor": feature_factor,
                                    "obs_noise_frac": obs_noise_frac,
                                    "obs_noise_model": "local_magnitude"}, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True,
                    help="Index whose case paths point at FULL-RES (10 m) NetCDFs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-per-case", type=int, default=DEFAULT_N_PER_CASE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dx", type=float, default=None,
                    help="Pin the full-res horizontal spacing [m]; default reads "
                         "each nc's grid_spacing_m attr (mixed-city corpora)")
    ap.add_argument("--dz", type=float, default=None,
                    help="Pin the full-res vertical spacing [m]; default follows --dx policy")
    ap.add_argument("--feature-factor", type=int, default=None,
                    help="Block-average factor for the model-visible field; default "
                         "rounds to the 40 m G12 target from each case's spacing")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--obs-noise-frac", type=float, default=OBS_NOISE_FRAC,
                    help="Gaussian obs-noise std as a fraction of the LOCAL wind magnitude")
    a = ap.parse_args()
    res = generate_from_index(a.index, a.out, a.n_per_case, a.seed, a.dx, a.dz,
                              a.feature_factor, a.obs_noise_frac,
                              shard_index=a.shard_index, shard_count=a.shard_count)
    print(json.dumps({"cases_written": len(res)}, indent=2))
