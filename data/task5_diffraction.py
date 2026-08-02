"""Building-diffraction footprint for Task 5 (urban UAM noise exposure).

The dominant structure of an urban UAV noise footprint is the acoustic shadow
cast by buildings, not the (secondary) wind refraction. Earlier revisions of
this task modelled occlusion as a binary insertion-loss penalty (a fixed
``OCCLUSION_PENALTY_DB`` whenever the 3D line of sight was blocked). In a dense
building field almost every path is blocked, so the binary model saturates to a
spatially uniform loss and carries no shadow structure.

This module replaces that with a proper single-screen barrier-diffraction model
(Maekawa / ISO 9613-2). For each source -> receiver path it finds the building
edge of maximum intrusion above the direct ray, computes the path-length
difference ``delta`` over that edge, and converts it to a frequency-dependent
attenuation via the Fresnel number ``N = 2 delta / lambda``:

    A_diff(f) = 10 log10(3 + 20 N)   for N > 0  (shadow zone), capped at 24 dB.

The result is a deep, graded shadow that varies with building height and with
source/receiver geometry: receivers just behind a tall tower are deeply
shadowed, receivers in open corridors are not. The 2.5D footprint radiates
``n_az`` azimuths from the source, samples the building-top height profile along
each ray, and marches the barrier search in range (numba-jitted), then maps the
polar diffraction field back to the (Y, X) ground grid.

Coordinate convention: the field passed in is expected to be already
re-referenced so that z = 0 is the LBM-LES fluid floor (the acoustic ground),
with the resolved buildings standing above it. ``src_z_m`` and ``rec_z_m`` are
heights above that floor.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - exercised wherever numba is absent
    def njit(*a, **k):
        # Support both @njit and @njit(cache=True). The previous one-liner
        # inverted the test and indexed an empty tuple on the parameterised
        # form, so any numba-less host (the A800) failed at import.
        def deco(f):
            return f
        if a and callable(a[0]):
            return a[0]
        return deco

try:
    from data.task5_acoustic import (F_BANDS_HZ, GROUND_LEVEL_IDX,
                                     max_source_range_m)
except ImportError:  # allow running as a script from data/
    from task5_acoustic import (F_BANDS_HZ, GROUND_LEVEL_IDX,
                                max_source_range_m)

C0 = 343.0
ATT_MAX_DB = 24.0


def building_height_map(fluid: np.ndarray, dz: float,
                        solid_thr: float = 0.5) -> np.ndarray:
    """Contiguous solid height above the ground plane, per (y, x) column, in m.

    The LBM-LES ``fluid`` field is a fluid-volume fraction (1 = open air, 0 =
    fully solid, fractional at partially occupied building/terrain cells), so a
    cell counts as solid when ``fluid < solid_thr``. A building is the run of
    solid cells starting at the ground (z index 0); the first open cell ends it.
    Open columns (fluid at the ground) get height 0. Callers pass a field that
    is already re-referenced so z index 0 is the acoustic ground (terrain top),
    making the returned height the building height above the street.
    """
    Z, Y, X = fluid.shape
    solid = fluid < solid_thr
    H = np.zeros((Y, X), np.float32)
    run = np.ones((Y, X), bool)
    for k in range(Z):
        run &= solid[k]
        H += run.astype(np.float32) * dz
    return H


@njit(cache=True)
def _barrier_delta(h_az, rr, z_s, z_r):
    """Path-length difference (m) over the max-intrusion barrier per (az, range).

    h_az: (n_az, nr) building-top height sampled along each azimuth ray.
    Returns delta (n_az, nr); delta <= 0 means the receiver is not shadowed.
    """
    n_az, nr = h_az.shape
    delta = np.zeros((n_az, nr))
    for ai in range(n_az):
        for j in range(2, nr):
            rrec = rr[j]
            if rrec <= 0.0:
                continue
            best = 0.0
            rb = 0.0
            hb = 0.0
            for k in range(1, j):
                line = z_s + (z_r - z_s) * (rr[k] / rrec)
                intr = h_az[ai, k] - line
                if intr > best:
                    best = intr
                    rb = rr[k]
                    hb = h_az[ai, k]
            if best <= 0.0:
                continue
            dd = np.sqrt(rrec * rrec + (z_r - z_s) * (z_r - z_s))
            dp = (np.sqrt(rb * rb + (hb - z_s) * (hb - z_s))
                  + np.sqrt((rrec - rb) * (rrec - rb) + (z_r - hb) * (z_r - hb)))
            delta[ai, j] = dp - dd
    return delta


def barrier_diffraction_band(fluid, dx, dz, src_xy_m, src_z_m, rec_z_m,
                             n_az=144, r_max_m=5000.0, att_max_db=ATT_MAX_DB):
    """Per-band building-diffraction attenuation field, shape (N_band, Y, X), dB >= 0.

    Aligned to ``F_BANDS_HZ``. The attenuation is the Maekawa single-screen loss
    of the highest building edge intruding on each source -> receiver path.
    """
    Z, Y, X = fluid.shape
    sx, sy = float(src_xy_m[0]), float(src_xy_m[1])
    H = building_height_map(fluid, dz)

    az = np.linspace(0.0, 2 * np.pi, n_az, endpoint=False)
    nr = int(round(r_max_m / dx)) + 1
    rr = np.linspace(0.0, r_max_m, nr)
    cos_a = np.cos(az)
    sin_a = np.sin(az)
    h_az = np.empty((n_az, nr), np.float32)
    for ai in range(n_az):
        ix = np.clip(((sx + rr * cos_a[ai]) / dx).astype(np.int64), 0, X - 1)
        iy = np.clip(((sy + rr * sin_a[ai]) / dx).astype(np.int64), 0, Y - 1)
        h_az[ai] = H[iy, ix]

    delta = _barrier_delta(h_az.astype(np.float64), rr.astype(np.float64),
                           float(src_z_m), float(rec_z_m))  # (n_az, nr)

    # Per-band Maekawa from the geometric delta (delta is frequency independent).
    att_polar = np.zeros((len(F_BANDS_HZ), n_az, nr), np.float32)
    pos = delta > 0.0
    for bi, f in enumerate(F_BANDS_HZ):
        lam = C0 / float(f)
        N = 2.0 * delta / lam
        a = np.zeros_like(delta)
        a[pos] = 10.0 * np.log10(3.0 + 20.0 * N[pos])
        att_polar[bi] = np.clip(a, 0.0, att_max_db).astype(np.float32)

    # Map polar (az, range) -> ground grid (Y, X) with azimuth-bilinear,
    # range-linear interpolation (matches task5_pe_footprint conventions).
    xs = (np.arange(X) + 0.5) * dx
    ys = (np.arange(Y) + 0.5) * dx
    xx, yy = np.meshgrid(xs, ys)
    # Receivers beyond rr[-1] would be handed the frozen last-sample attenuation
    # while free-field spreading keeps decaying, so callers must size r_max_m to
    # the furthest receiver (``task5_acoustic.max_source_range_m``). The clip
    # then only guards floating-point overshoot at the very last cell.
    rrec = np.clip(np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2), rr[0], rr[-1])
    azg = np.mod(np.arctan2(yy - sy, xx - sx), 2 * np.pi)
    daz = 2 * np.pi / n_az
    a0 = np.floor(azg / daz).astype(int) % n_az
    a1 = (a0 + 1) % n_az
    wa = (azg - a0 * daz) / daz

    out = np.zeros((len(F_BANDS_HZ), Y, X), np.float32)
    for bi in range(len(F_BANDS_HZ)):
        ap = att_polar[bi]
        d0 = np.zeros_like(rrec)
        d1 = np.zeros_like(rrec)
        for a in np.unique(a0):
            m = a0 == a
            d0[m] = np.interp(rrec[m], rr, ap[a])
        for a in np.unique(a1):
            m = a1 == a
            d1[m] = np.interp(rrec[m], rr, ap[a])
        out[bi] = ((1 - wa) * d0 + wa * d1).astype(np.float32)
    return out, F_BANDS_HZ


if __name__ == "__main__":
    import time
    from pathlib import Path
    d = np.load(Path(__file__).resolve().parent.parent / "data" / "slices" / "ANG_90_3d_crop.npz")
    fluid = d["fluid"]; dx = float(d["dx"]); dz = float(d["dz"])
    # Re-reference to the LES floor: the two solid wall layers below the lowest
    # resolved fluid level are cropped off (same index the reference solver uses).
    fl2 = fluid[GROUND_LEVEL_IDX:].astype(np.float32)
    Z, Y, X = fl2.shape
    sx, sy = (X // 2) * dx, (Y // 2) * dx
    t0 = time.time()
    att, _ = barrier_diffraction_band(fl2, dx, dz, (sx, sy), 160.0, 80.0,
                                      n_az=144,
                                      r_max_m=max_source_range_m(Y, X, dx, sx, sy))
    b = att[4]  # ~500 Hz band
    print(f"diffraction footprint in {time.time()-t0:.1f}s  shape {att.shape}")
    print(f"500 Hz band: mean={b.mean():.2f} std={b.std():.2f} max={b.max():.1f} "
          f"frac>=6={(b>=6).mean():.3f} frac>=12={(b>=12).mean():.3f}")
