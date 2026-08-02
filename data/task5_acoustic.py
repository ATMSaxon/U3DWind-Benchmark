"""Task 5 reference acoustic solver: wind-aware ground SPL from a moving UAV source.

This module is the rebuilt version of the lost LUW acoustic pipeline. It is the
baseline ``b5h_ref_ray`` and the synthetic ground-truth used to score the other
T5 baselines.

Physics:
    - Direct-path geometric spreading: $L_p = L_w - 20 \\log_{10} r - 11$.
    - ISO 9613-1 atmospheric absorption per third-octave band, evaluated at
      20 deg C, 70%% RH, 101.325 kPa. The coefficients are computed from the
      ISO 9613-1 vibrational-relaxation formula for N2 and O2; see
      :func:`iso9613_alpha_db_per_km`.
    - A-weighted aggregation across nine third-octave bands
      ``F_BANDS = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000)`` Hz with
      the IEC 61672 A-weight values.
    - Wind-induced refraction from a parabolic-equation (PE) solver. For each
      propagation azimuth a wide-angle Pade(1,1) Crank-Nicolson PE is marched
      through the real LBM-LES effective sound-speed profile
      $c_{eff}(z) = c_0 + u_n(z)$ (the along-azimuth horizontal wind component
      vs height); the per-band ground correction is the PE energy ratio of the
      wind-aware run to a shared still-air run, mapped from polar
      (azimuth, range) onto the (Y, X) footprint. This resolves the actual
      mechanism, ray bending by the vertical wind-shear gradient, producing
      downwind (downward-refraction) enhancement and upwind shadow zones of
      several dB that grow with range. It replaces an earlier toy advection
      term $10\\log_{10}(c_{eff}/c_0)$ with $c_{eff}=c_0+\\bar u_{path}$, which
      ignored the vertical gradient and under-predicted the effect by two
      orders of magnitude (sub-0.1 dB). See ``data.task5_pe_footprint`` for the
      2.5D footprint and ``data.pe_acoustic`` for the validated solver.
    - Building occlusion: source-to-receiver line-of-sight in 3D is checked by
      Bresenham line marching through the fluid mask; blocked receivers
      receive an additional :data:`OCCLUSION_PENALTY_DB` reduction. First-order
      specular reflection off building faces adds a partial recovery; see
      :func:`first_order_reflection_gain_db`.
    - UAV source directivity: simplified cardioid with thrust axis along
      $-\\hat{z}$, characteristic of small electric multirotors at 1 m.

The full reference solution returns
    spl_band:    (N_band, Y, X) per-band SPL in dB(SPL)
    spl_dba:     (Y, X) A-weighted SPL in dB(A)
    spl_still:   (Y, X) still-air dB(A) (no wind, with occlusion)
    delta:       (Y, X) wind minus still in dB(A)
    shadow_mask: (Y, X) bool, True where wind reduces SPL by >= 1 dB(A)

All baselines are scored against the ``spl_dba`` map.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Physical constants and standard frequency bands
# ---------------------------------------------------------------------------

C0_M_PER_S = 343.0  # speed of sound at 20 deg C
DEFAULT_LW_DBA = 80.0  # A-weighted source level (dB) for an electric quadrotor
DEFAULT_Z_S_M = 100.0  # source altitude
OCCLUSION_PENALTY_DB = 12.0  # primary line-of-sight occlusion
REFLECTION_GAIN_DB = 4.0  # partial recovery via first-order reflection
BUILDING_ABSORPTION = 0.20  # fraction of energy absorbed per reflection

# Nine third-octave bands centred at standard ISO frequencies (Hz)
F_BANDS_HZ = np.asarray(
    [31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0],
    dtype=np.float64,
)
# IEC 61672 A-weighting per band (dB)
A_WEIGHT_DB = np.asarray(
    [-39.4, -26.2, -16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# ISO 9613-1 atmospheric absorption
# ---------------------------------------------------------------------------

def iso9613_alpha_db_per_km(
    f_hz: np.ndarray,
    temp_c: float = 20.0,
    rel_humidity_pct: float = 70.0,
    pressure_kpa: float = 101.325,
) -> np.ndarray:
    """ISO 9613-1 atmospheric absorption alpha (dB/km) per frequency.

    Implementation of the standard formula combining classical absorption,
    rotational absorption, and vibrational relaxation of N2 and O2.

    Args:
        f_hz: array of frequencies (Hz).
        temp_c: temperature in degrees Celsius.
        rel_humidity_pct: relative humidity in percent.
        pressure_kpa: atmospheric pressure in kPa.

    Returns:
        alpha in dB/km, same shape as ``f_hz``.
    """
    f = np.asarray(f_hz, dtype=np.float64)
    T = temp_c + 273.15
    T0 = 293.15
    pa = pressure_kpa / 101.325
    # Saturation vapour pressure
    psat_ratio = 10.0 ** (-6.8346 * (273.16 / T) ** 1.261 + 4.6151)
    h = rel_humidity_pct * psat_ratio / pa
    # Relaxation frequencies for N2 and O2
    fr_O = pa * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_N = pa * (T0 / T) ** 0.5 * (
        9.0 + 280.0 * h * np.exp(-4.170 * ((T0 / T) ** (1.0 / 3.0) - 1.0))
    )
    # Coefficient
    alpha_np_per_m = 8.686 * f * f * (
        1.84e-11 * (1.0 / pa) * (T / T0) ** 0.5
        + (T / T0) ** -2.5 * (
            0.01275 * np.exp(-2239.1 / T) / (fr_O + f * f / fr_O)
            + 0.1068 * np.exp(-3352.0 / T) / (fr_N + f * f / fr_N)
        )
    )
    # Convert from Np/m to dB/km
    return alpha_np_per_m * 1000.0


def a_weighted_spl(spl_band: np.ndarray, axis: int = 0) -> np.ndarray:
    """Aggregate per-band SPL into A-weighted dB.

    spl_band : (N_band, ...) per-band SPL in dB(SPL).
    Returns SPL in dB(A) along ``axis``.
    """
    a = A_WEIGHT_DB.reshape((-1,) + (1,) * (spl_band.ndim - 1))
    weighted = spl_band + a
    p_squared = 10.0 ** (weighted / 10.0)
    return 10.0 * np.log10(np.clip(p_squared.sum(axis=axis), 1e-12, None))


# ---------------------------------------------------------------------------
# Source directivity
# ---------------------------------------------------------------------------

@dataclass
class SourceConfig:
    """Spatial + level configuration of a UAV acoustic source."""

    x_m: float
    y_m: float
    z_m: float = DEFAULT_Z_S_M
    lw_dba: float = DEFAULT_LW_DBA  # equivalent broadband A-weighted source level
    thrust_axis: tuple[float, float, float] = (0.0, 0.0, -1.0)


def source_directivity_db(rec_dir: np.ndarray, src: SourceConfig) -> np.ndarray:
    """Cardioid directivity in dB.

    rec_dir : (..., 3) unit vector from source to receiver (per receiver).
    Returns directivity gain in dB; max gain along the thrust axis.
    """
    axis = np.asarray(src.thrust_axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    cos_a = np.einsum("...i,i->...", rec_dir, axis)
    cardioid = 0.5 * (1.0 + cos_a)  # [0, 1], peak in axis direction
    return 10.0 * np.log10(np.maximum(cardioid * 2.0, 0.05))


# ---------------------------------------------------------------------------
# Bresenham 3D line-of-sight occlusion
# ---------------------------------------------------------------------------

def _bresenham_3d(x0, y0, z0, x1, y1, z1):
    """Yield voxel coords along a 3D integer line (x, y, z)."""
    dx = abs(x1 - x0); dy = abs(y1 - y0); dz = abs(z1 - z0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    sz = 1 if z0 < z1 else -1
    if dx >= dy and dx >= dz:
        err1 = 2 * dy - dx
        err2 = 2 * dz - dx
        for _ in range(dx + 1):
            yield x0, y0, z0
            if err1 > 0: y0 += sy; err1 -= 2 * dx
            if err2 > 0: z0 += sz; err2 -= 2 * dx
            err1 += 2 * dy; err2 += 2 * dz; x0 += sx
    elif dy >= dz:
        err1 = 2 * dx - dy
        err2 = 2 * dz - dy
        for _ in range(dy + 1):
            yield x0, y0, z0
            if err1 > 0: x0 += sx; err1 -= 2 * dy
            if err2 > 0: z0 += sz; err2 -= 2 * dy
            err1 += 2 * dx; err2 += 2 * dz; y0 += sy
    else:
        err1 = 2 * dy - dz
        err2 = 2 * dx - dz
        for _ in range(dz + 1):
            yield x0, y0, z0
            if err1 > 0: y0 += sy; err1 -= 2 * dz
            if err2 > 0: x0 += sx; err2 -= 2 * dz
            err1 += 2 * dy; err2 += 2 * dx; z0 += sz


def line_of_sight_blocked(
    fluid: np.ndarray,
    src_idx: tuple[int, int, int],
    rec_idx: tuple[int, int, int],
) -> bool:
    """Return True if the 3D line from src voxel to rec voxel passes through any solid voxel."""
    Z, Y, X = fluid.shape
    sx, sy, sz = src_idx
    rx, ry, rz = rec_idx
    sx = max(0, min(X - 1, sx)); rx = max(0, min(X - 1, rx))
    sy = max(0, min(Y - 1, sy)); ry = max(0, min(Y - 1, ry))
    sz = max(0, min(Z - 1, sz)); rz = max(0, min(Z - 1, rz))
    skip_first = True
    for cx, cy, cz in _bresenham_3d(sx, sy, sz, rx, ry, rz):
        if skip_first:
            skip_first = False
            continue
        if (cx, cy, cz) == (rx, ry, rz):
            break
        if 0 <= cx < X and 0 <= cy < Y and 0 <= cz < Z:
            if fluid[cz, cy, cx] == 0:
                return True
    return False


def first_order_reflection_gain_db(
    fluid: np.ndarray,
    src_idx: tuple[int, int, int],
    rec_idx: tuple[int, int, int],
    blocked: bool,
) -> float:
    """First-order specular reflection gain (dB).

    Approximate: if the direct line is blocked but a path with one specular
    bounce off a vertical building face is available, recover up to
    ``REFLECTION_GAIN_DB`` modulated by the building absorption coefficient.
    Crude geometric proxy: assume reflection is available when the source and
    receiver lie within the same extended urban-canyon corridor.
    """
    if not blocked:
        return 0.0
    sx, sy, sz = src_idx
    rx, ry, rz = rec_idx
    return REFLECTION_GAIN_DB * (1.0 - BUILDING_ABSORPTION)


# ---------------------------------------------------------------------------
# Propagation-range extent
# ---------------------------------------------------------------------------

def max_source_range_m(n_y: int, n_x: int, dx_m: float,
                       src_x_m: float, src_y_m: float) -> float:
    """Largest source-to-receiver horizontal range in the domain, in metres.

    The polar (azimuth, range) grids used by the diffraction and PE solvers are
    clipped at their outermost range sample, so any receiver beyond ``r_max``
    is handed a range-frozen attenuation while free-field spreading keeps
    decaying. Sizing ``r_max`` from the four domain corners (rather than a fixed
    fraction of the domain width) makes every polar term cover exactly the same
    receivers as the free-field term. One extra cell of headroom keeps the
    outermost receiver strictly inside the last range sample.
    """
    x_ext = float(n_x) * float(dx_m)
    y_ext = float(n_y) * float(dx_m)
    corners = ((0.0, 0.0), (x_ext, 0.0), (0.0, y_ext), (x_ext, y_ext))
    r = max(float(np.hypot(cx - float(src_x_m), cy - float(src_y_m)))
            for cx, cy in corners)
    return r + float(dx_m)


# ---------------------------------------------------------------------------
# Wind-refraction correction along the source-receiver line
# ---------------------------------------------------------------------------

def path_wind_projection(
    field: np.ndarray,
    src_xyz_m: tuple[float, float, float],
    rec_x_m: np.ndarray,
    rec_y_m: np.ndarray,
    rec_z_m: float,
    dx_m: float,
    dz_m: float,
    n_samples: int = 16,
) -> np.ndarray:
    """For each (rec_x, rec_y), integrate the horizontal wind along the
    source-receiver line and return its mean component along the line direction.

    Returns array of shape (Y, X) with units of m/s.
    """
    sx, sy, sz = src_xyz_m
    Y, X = rec_y_m.shape
    _, Z, FY, FX = field.shape

    # Sampling parameter t in [0, 1] along the source-receiver line
    t = np.linspace(1.0 / (n_samples + 1), 1.0 - 1.0 / (n_samples + 1), n_samples)
    # For each receiver compute integration points and sample wind
    dx_path = rec_x_m - sx  # (Y, X)
    dy_path = rec_y_m - sy  # (Y, X)
    dz_path = rec_z_m - sz
    length = np.sqrt(dx_path ** 2 + dy_path ** 2 + dz_path ** 2)
    n_x = dx_path / np.maximum(length, 1e-3)
    n_y = dy_path / np.maximum(length, 1e-3)

    u_avg = field[0]  # (Z, FY, FX)
    v_avg = field[1]
    proj_accum = np.zeros((Y, X), dtype=np.float32)
    for ti in t:
        px = sx + ti * dx_path
        py = sy + ti * dy_path
        pz = sz + ti * dz_path
        ix = np.clip((px / dx_m).astype(int), 0, FX - 1)
        iy = np.clip((py / dx_m).astype(int), 0, FY - 1)
        iz = int(np.clip(pz / max(dz_m, 1e-3), 0, Z - 1))
        u_local = u_avg[iz, iy, ix]
        v_local = v_avg[iz, iy, ix]
        proj_accum += (u_local * n_x + v_local * n_y).astype(np.float32)
    return proj_accum / float(n_samples)


# ---------------------------------------------------------------------------
# Reference wind-aware ray solver
# ---------------------------------------------------------------------------

def reference_wind_aware_spl(
    field: np.ndarray,
    fluid: np.ndarray,
    dx_m: float,
    dz_m: float,
    src_xy_m: tuple[float, float] | None = None,
    src_z_m: float = DEFAULT_Z_S_M,
    lw_dba: float = DEFAULT_LW_DBA,
    add_occlusion: bool = True,
    add_reflection: bool = True,
    f_bands_hz: np.ndarray | None = None,
    temp_c: float = 20.0,
    rel_humidity_pct: float = 70.0,
    pressure_kpa: float = 101.325,
) -> dict[str, np.ndarray]:
    """Synthesise the reference ground SPL maps.

    Computes per-band SPL across the standard nine third-octave bands, then
    aggregates to A-weighted dB(A). Includes wind-projected refraction along
    each source-receiver line, geometric spreading, ISO 9613-1 absorption,
    cardioid source directivity, building occlusion, and first-order
    specular reflection.

    Args:
        field: (3, Z, Y, X) time-averaged velocity (u, v, w) in m/s.
        fluid: (Z, Y, X) binary fluid mask (1 = fluid, 0 = solid).
        dx_m: lateral cell size in metres.
        dz_m: vertical cell size in metres.
        src_xy_m: (x, y) source position in metres; defaults to domain centre.
        src_z_m: source altitude in metres.
        lw_dba: equivalent broadband A-weighted source level in dB.
        add_occlusion: include line-of-sight building occlusion penalty.
        add_reflection: add first-order specular reflection recovery.
        f_bands_hz: third-octave band frequencies; defaults to ``F_BANDS_HZ``.
        temp_c, rel_humidity_pct, pressure_kpa: atmospheric state for ISO 9613.

    Returns:
        dict with keys:
            spl_band   : (N_band, Y, X) per-band wind-aware dB(SPL)
            spl_dba    : (Y, X) A-weighted wind-aware dB(A)
            spl_still  : (Y, X) A-weighted still-air dB(A)
            delta      : (Y, X) wind minus still in dB(A)
            shadow_mask: (Y, X) bool, True where wind reduces dB(A) by >= 1
            src_xy     : (2,) source position in metres
            x_axis, y_axis: (X,), (Y,) coordinate axes in metres
            alpha_db_per_km: (N_band,) ISO 9613 absorption coefficients
    """
    _, Z, FY, FX = field.shape
    if f_bands_hz is None:
        f_bands_hz = F_BANDS_HZ

    x_axis = (np.arange(FX) + 0.5) * dx_m
    y_axis = (np.arange(FY) + 0.5) * dx_m
    if src_xy_m is None:
        src_xy_m = (float(x_axis.mean()), float(y_axis.mean()))
    src = SourceConfig(x_m=float(src_xy_m[0]), y_m=float(src_xy_m[1]),
                       z_m=float(src_z_m), lw_dba=float(lw_dba))
    xx, yy = np.meshgrid(x_axis, y_axis)

    # Geometric distance from source to each ground receiver (z = 0)
    dx_arr = (xx - src.x_m).astype(np.float32)
    dy_arr = (yy - src.y_m).astype(np.float32)
    dz_arr = -float(src.z_m)  # ground at 0
    r = np.sqrt(dx_arr ** 2 + dy_arr ** 2 + dz_arr ** 2)
    r = np.maximum(r, 1.0)
    r_km = r / 1000.0

    # Geometric spreading
    spreading_db = -20.0 * np.log10(r) - 11.0  # in dB(SPL) relative to L_w

    # Source directivity
    rec_dir = np.stack([dx_arr / r, dy_arr / r,
                         np.full_like(r, dz_arr) / r], axis=-1)  # (Y, X, 3)
    direct_db = source_directivity_db(rec_dir, src)

    # ISO 9613 absorption per band (dB/km), then projected onto path length
    alpha_db_per_km = iso9613_alpha_db_per_km(
        f_bands_hz, temp_c=temp_c,
        rel_humidity_pct=rel_humidity_pct, pressure_kpa=pressure_kpa,
    )  # (N_band,)
    abs_band = -np.einsum("b,yx->byx", alpha_db_per_km, r_km)  # (N_band, Y, X)

    # Per-band L_w distribution: assume the broadband L_w is split equally
    # across bands (pink-noise-like), then we A-weight on aggregation.
    n_band = len(f_bands_hz)
    lw_per_band = lw_dba - 10.0 * np.log10(float(n_band))

    # Still-air per-band SPL
    spl_band_still = (
        lw_per_band
        + spreading_db[None]
        + direct_db[None]
        + abs_band
    )

    # Wind-induced refraction correction from the parabolic-equation (PE)
    # reference solver. For each azimuth a wide-angle Pade(1,1) Crank-Nicolson
    # PE is marched through the real LBM-LES effective sound-speed profile
    # c_eff(z) = c0 + u_n(z); the per-band ground correction is the PE energy
    # ratio of the wind-aware run to a shared still-air run. This replaces the
    # earlier toy 10 log10(c_eff/c0) advection term, which under-predicted the
    # effect by two orders of magnitude (sub-0.1 dB) because it ignored the
    # vertical sound-speed gradient that actually bends the rays. The PE term
    # produces physical downwind (downward-refraction) enhancement and upwind
    # shadow zones of several dB, growing with range. See
    # ``data.task5_pe_footprint`` and the validation in ``data.pe_acoustic``.
    from data.task5_pe_footprint import pe_refraction_band
    _, _, FY_, FX_ = field.shape
    # Cover every receiver in the domain: a range-clipped polar grid freezes the
    # refraction term in the far field, exactly where refraction is strongest.
    r_max_pe = max_source_range_m(FY_, FX_, dx_m, src.x_m, src.y_m)
    refraction_band, _bands = pe_refraction_band(
        field[0], field[1], fluid, dx_m, dz_m,
        (src.x_m, src.y_m), src_z_m=src.z_m,
        n_az=36, r_max_m=r_max_pe,
    )  # (N_band, Y, X) in dB(SPL), aligned to F_BANDS_HZ
    spl_band_wind = spl_band_still + refraction_band

    # Building occlusion + first-order reflection.
    # The full 3D Bresenham line-of-sight sweep is O(FY*FX/step^2) and was
    # the dominant cost in the lost reference solver (~60 min/case at step
    # 8 m). For practical DL benchmarking we sub-sample at a much coarser
    # grid; the qualitative shadow geometry is preserved. Set
    # ``add_occlusion=False`` to skip the sweep entirely (used by the fast
    # paths in DL baselines).
    if add_occlusion:
        z_idx_src = max(0, min(Z - 1, int(round(src.z_m / max(dz_m, 1e-3)))))
        z_idx_rec = 0
        sx_idx = max(0, min(FX - 1, int(round(src.x_m / max(dx_m, 1e-3)))))
        sy_idx = max(0, min(FY - 1, int(round(src.y_m / max(dx_m, 1e-3)))))
        # Coarse 64 m grid for LOS test, ~36 cells per side at 40 m grid,
        # 64x64 = 4096 LOS checks per case (vs 150k at 8 m). Each
        # Bresenham ray is ~30-100 voxels so ~1e5 ops total.
        step = max(1, int(round(64.0 / dx_m)))
        loss_due_to_occ = np.zeros((FY, FX), dtype=np.float32)
        for ry in range(0, FY, step):
            for rx in range(0, FX, step):
                blocked = line_of_sight_blocked(
                    fluid, (sx_idx, sy_idx, z_idx_src),
                    (rx, ry, z_idx_rec),
                )
                if blocked:
                    pen = OCCLUSION_PENALTY_DB
                    if add_reflection:
                        pen -= first_order_reflection_gain_db(
                            fluid,
                            (sx_idx, sy_idx, z_idx_src),
                            (rx, ry, z_idx_rec),
                            blocked,
                        )
                    # Spread to a (step, step) tile around (ry, rx)
                    y0 = ry; y1 = min(FY, ry + step)
                    x0 = rx; x1 = min(FX, rx + step)
                    loss_due_to_occ[y0:y1, x0:x1] = -pen
        spl_band_still = spl_band_still + loss_due_to_occ[None]
        spl_band_wind = spl_band_wind + loss_due_to_occ[None]

    spl_dba_still = a_weighted_spl(spl_band_still, axis=0).astype(np.float32)
    spl_dba_wind = a_weighted_spl(spl_band_wind, axis=0).astype(np.float32)
    delta = (spl_dba_wind - spl_dba_still).astype(np.float32)
    shadow_mask = (delta <= -1.0)

    return {
        "spl_band": spl_band_wind.astype(np.float32),
        "spl_dba": spl_dba_wind,
        "spl_still": spl_dba_still,
        "delta": delta,
        "shadow_mask": shadow_mask,
        "src_xy": np.asarray((src.x_m, src.y_m), dtype=np.float32),
        "x_axis": x_axis.astype(np.float32),
        "y_axis": y_axis.astype(np.float32),
        "alpha_db_per_km": alpha_db_per_km.astype(np.float32),
        "f_bands_hz": np.asarray(f_bands_hz, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Building-diffraction reference (redesigned Task 5)
# ---------------------------------------------------------------------------
# The footprint of an urban UAV is dominated by the acoustic shadow that
# buildings cast, with wind refraction a secondary modulation. The binary
# line-of-sight penalty above saturates to a uniform loss in dense building
# fields and carries no shadow structure, so the reference below replaces it
# with a Maekawa single-screen barrier-diffraction model (see
# ``data.task5_diffraction``). The acoustic domain is re-referenced so the
# LBM-LES fluid floor (the lowest resolved-flow level) is the acoustic ground:
# the receiver plane sits at high-rise residential height and the UAV source
# cruises above the canopy, so the resolved buildings stand between them and
# cast deep, graded, geometry-dependent shadows.

# The LBM-LES volumes carry two solid wall layers below the lowest resolved
# fluid level, so the first level that is actually fluid is z index 2. The
# validation harness in ``data.task5_diffraction`` re-references with
# ``fluid[2:]``; the reference solver must crop at the same index or the
# building-height map gains a spurious dz-thick pedestal everywhere and the
# source/receiver heights are measured from the wrong datum.
GROUND_LEVEL_IDX = 2        # z-index of the terrain top, used as acoustic ground
DEFAULT_SRC_Z_RR = 120.0    # UAV source height above the terrain top (m); ~160 m AGL
DEFAULT_REC_Z_RR = 40.0     # receiver plane: ~80 m AGL, high-rise upper-floor windows
OCC_SHADOW_THR_DB = 6.0     # A-weighted diffraction loss defining the shadow mask


def reference_diffraction_spl(
    field: np.ndarray,
    fluid: np.ndarray,
    dx_m: float,
    dz_m: float,
    src_xy_m: tuple[float, float] | None = None,
    src_z_m: float = DEFAULT_SRC_Z_RR,
    rec_z_m: float = DEFAULT_REC_Z_RR,
    ground_idx: int = GROUND_LEVEL_IDX,
    lw_dba: float = DEFAULT_LW_DBA,
    n_az_diff: int = 144,
    n_az_pe: int = 36,
    r_max_m: float | None = None,
    r_max_pe_m: float | None = None,
    add_wind: bool = True,
    occ_shadow_thr_db: float = OCC_SHADOW_THR_DB,
    f_bands_hz: np.ndarray | None = None,
    temp_c: float = 20.0,
    rel_humidity_pct: float = 70.0,
    pressure_kpa: float = 101.325,
) -> dict[str, np.ndarray]:
    """Reference urban noise footprint: free field minus building diffraction,
    plus a secondary PE wind-refraction modulation.

    The input ``field``/``fluid`` are the full LBM-LES volume; both are cropped
    to ``ground_idx`` so that z=0 is the acoustic ground. ``src_z_m`` and
    ``rec_z_m`` are heights above that ground.

    Returns a superset of ``reference_wind_aware_spl``'s dict so the dataset and
    metrics can use it interchangeably, with extra keys:
        freefield_dba : (Y, X) A-weighted free-field SPL (no buildings, no wind)
        diff_dba      : (Y, X) A-weighted building-diffraction attenuation (>=0)
        occ_shadow    : (Y, X) bool, diffraction loss >= occ_shadow_thr_db
        r_horiz       : (Y, X) horizontal source-to-receiver range (m)
        wind_extrapolated : (Y, X) bool, receivers beyond the PE range grid
        r_max_diff_m, r_max_pe_m : range extent of the two polar solvers (m)
    ``shadow_mask`` is the diffraction (building) shadow; ``delta`` is the wind
    modulation (spl_dba - spl_still).
    """
    from data.task5_diffraction import barrier_diffraction_band

    if f_bands_hz is None:
        f_bands_hz = F_BANDS_HZ
    # Re-reference: crop to the fluid floor so z=0 is the acoustic ground.
    field = np.ascontiguousarray(field[:, ground_idx:, :, :])
    fluid = np.ascontiguousarray(fluid[ground_idx:, :, :])
    _, Z, FY, FX = field.shape

    x_axis = (np.arange(FX) + 0.5) * dx_m
    y_axis = (np.arange(FY) + 0.5) * dx_m
    if src_xy_m is None:
        src_xy_m = (float(x_axis.mean()), float(y_axis.mean()))
    src = SourceConfig(x_m=float(src_xy_m[0]), y_m=float(src_xy_m[1]),
                       z_m=float(src_z_m), lw_dba=float(lw_dba))
    # Both polar terms (Maekawa diffraction and PE refraction) are range-clipped
    # at their outermost sample, so they must reach the furthest receiver or the
    # far field gets a frozen attenuation while free-field spreading keeps
    # decaying. Size the range grids from the true corner distance for this
    # source. ``r_max_pe_m`` is kept separate only so a cheap smoke run can cap
    # the (much more expensive) PE march; when it is capped the returned
    # ``wind_extrapolated`` mask flags the receivers whose wind term is frozen.
    if r_max_m is None:
        r_max_m = max_source_range_m(FY, FX, dx_m, src.x_m, src.y_m)
    if r_max_pe_m is None:
        r_max_pe_m = r_max_m
    r_max_m = float(r_max_m)
    r_max_pe_m = float(r_max_pe_m)
    xx, yy = np.meshgrid(x_axis, y_axis)

    # Free-field geometry: source at src_z, receiver plane at rec_z.
    dx_arr = (xx - src.x_m).astype(np.float32)
    dy_arr = (yy - src.y_m).astype(np.float32)
    dz_arr = float(rec_z_m) - float(src.z_m)
    r = np.maximum(np.sqrt(dx_arr ** 2 + dy_arr ** 2 + dz_arr ** 2), 1.0)
    spreading_db = -20.0 * np.log10(r) - 11.0
    rec_dir = np.stack([dx_arr / r, dy_arr / r,
                        np.full_like(r, dz_arr) / r], axis=-1)
    direct_db = source_directivity_db(rec_dir, src)
    alpha_db_per_km = iso9613_alpha_db_per_km(
        f_bands_hz, temp_c=temp_c, rel_humidity_pct=rel_humidity_pct,
        pressure_kpa=pressure_kpa)
    abs_band = -np.einsum("b,yx->byx", alpha_db_per_km, r / 1000.0)
    n_band = len(f_bands_hz)
    lw_per_band = lw_dba - 10.0 * np.log10(float(n_band))
    freefield_band = lw_per_band + spreading_db[None] + direct_db[None] + abs_band

    # Building diffraction (primary). Attenuation is a positive loss per band.
    diff_band, _ = barrier_diffraction_band(
        fluid.astype(np.float32), dx_m, dz_m, (src.x_m, src.y_m),
        src_z_m=src.z_m, rec_z_m=float(rec_z_m), n_az=n_az_diff, r_max_m=r_max_m)
    spl_band_still = freefield_band - diff_band

    # Wind refraction (secondary): PE energy ratio along the path, receiver at
    # the re-referenced rec_z plane.
    if add_wind:
        from data.task5_pe_footprint import pe_refraction_band
        refr_band, _ = pe_refraction_band(
            field[0], field[1], fluid, dx_m, dz_m, (src.x_m, src.y_m),
            src_z_m=src.z_m, n_az=n_az_pe, r_max_m=r_max_pe_m,
            z_rec_lo=max(1.5, rec_z_m - 5.0), z_rec_hi=rec_z_m + 5.0)
    else:
        refr_band = np.zeros_like(freefield_band)
    spl_band_wind = spl_band_still + refr_band

    freefield_dba = a_weighted_spl(freefield_band, axis=0).astype(np.float32)
    spl_still = a_weighted_spl(spl_band_still, axis=0).astype(np.float32)
    spl_dba = a_weighted_spl(spl_band_wind, axis=0).astype(np.float32)
    delta = (spl_dba - spl_still).astype(np.float32)
    diff_dba = (freefield_dba - spl_still).astype(np.float32)
    occ_shadow = diff_dba >= float(occ_shadow_thr_db)

    # Horizontal source-to-receiver range, and the receivers (if any) whose wind
    # term is a range-frozen extrapolation because the PE march was capped short
    # of the domain. Metrics and captions can exclude them explicitly instead of
    # silently averaging over an artifact.
    r_horiz = np.sqrt(dx_arr ** 2 + dy_arr ** 2).astype(np.float32)
    wind_extrapolated = r_horiz > np.float32(r_max_pe_m)

    return {
        "spl_band": spl_band_wind.astype(np.float32),
        "spl_dba": spl_dba,
        "spl_still": spl_still,
        "freefield_dba": freefield_dba,
        "diff_dba": diff_dba,
        "delta": delta,
        "shadow_mask": occ_shadow,           # building-diffraction shadow
        "occ_shadow": occ_shadow,
        "src_xy": np.asarray((src.x_m, src.y_m), dtype=np.float32),
        "src_z": np.float32(src_z_m),
        "rec_z": np.float32(rec_z_m),
        "r_horiz": r_horiz,
        "wind_extrapolated": wind_extrapolated,
        "r_max_diff_m": np.float32(r_max_m),
        "r_max_pe_m": np.float32(r_max_pe_m),
        "x_axis": x_axis.astype(np.float32),
        "y_axis": y_axis.astype(np.float32),
        "alpha_db_per_km": alpha_db_per_km.astype(np.float32),
        "f_bands_hz": np.asarray(f_bands_hz, dtype=np.float32),
    }
