"""2.5D PE noise footprint: turn the validated single-azimuth CNPE solver
(``pe_acoustic.py``) into a ground SPL refraction-correction field over the
(Y, X) receiver grid, driven by the real 3D LBM-LES wind.

Method (standard 2.5D PE):
    - Radiate N_az azimuths from the source. For each azimuth phi, build a
      range-independent effective sound-speed profile c_eff(z) = c0 + u_n(z),
      where u_n(z) is the along-azimuth horizontal wind component averaged
      over the propagation range from the real 3D field (no-slip taper below
      the lowest resolved fluid level).
    - March a batched wide-angle Pade(1,1) CNPE over all azimuths plus one
      shared still-air profile at once, per third-octave band. The march is
      numba-jitted and accumulates only the near-ground receiver-band energy
      vs range, so memory and Python overhead are negligible.
    - The wind refraction correction per band is the energy ratio of each
      wind-aware azimuth to the still-air run:
        dL_band(phi, r) = 10 log10( <|p_wind|^2>_z / <|p_still|^2>_z ).
    - Map polar (phi, r) onto the (Y, X) ground grid and return
      refraction_band aligned to the nine standard third-octave bands, to be
      added to the still-air per-band SPL by the reference solver (it replaces
      the previous toy 10 log10(c_eff/c0) term).

PE is run on the absorption-relevant low/mid bands only (31.5 Hz to 500 Hz).
The higher bands are NOT marched and are NOT filled with a copy of the top PE
band: their correction is exactly zero, so the emitted per-band field carries a
wind term only where one was actually solved. Broadcasting the 500 Hz result
into 1k-8k used to put a fabricated wind term on 44-75 percent of the
A-weighted energy, which made the dB(A) wind column partly synthetic and the
per-band column unreadable. ``pe_band_coverage()`` exports which bands are
physical so the summary, and hence the table caption, can say so.

The physics (refraction from the real vertical wind shear) is identical to the
validated single-azimuth solver in pe_acoustic.py.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - same numba-less fallback as task5_diffraction
    def njit(*a, **k):
        def deco(f):
            return f
        if a and callable(a[0]):
            return a[0]
        return deco

try:
    from data.pe_acoustic import (C0_M_PER_S, delany_bazley_admittance,
                                   gaussian_starter)
except ImportError:  # allow running from within the data/ directory
    from pe_acoustic import (C0_M_PER_S, delany_bazley_admittance,
                             gaussian_starter)

F_BANDS_HZ = np.asarray([31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0,
                         4000.0, 8000.0], dtype=np.float64)
PE_BAND_IDX = (0, 1, 2, 3, 4)  # 31.5 .. 500 Hz marched with PE
# Bands above this are NOT marched and get a zero correction, not a copy of the
# top PE band. The wind term is therefore resolved only at and below 500 Hz and
# is absent (rather than fabricated) above it. Callers that report per-band or
# A-weighted wind metrics must say so; ``pe_band_coverage()`` is exported for
# exactly that and is stamped into every Task 5 summary.
PE_BAND_RESOLVED_MAX_HZ = float(F_BANDS_HZ[max(PE_BAND_IDX)])
PE_BAND_RESOLVED = tuple(i in PE_BAND_IDX for i in range(len(F_BANDS_HZ)))


def pe_band_coverage() -> dict:
    """Which third-octave bands carry a physically marched wind correction.

    Returned as plain Python so it can be written straight into summary.json:

        wind_bands_hz            : all nine third-octave centre frequencies
        wind_band_resolved       : per-band bool, True where PE was marched
        wind_band_resolved_hz    : the marched subset
        wind_band_resolved_max_hz: highest marched band
        wind_band_unmarched_hz   : bands whose wind correction is identically 0
        wind_band_broadcast_above_max : False since the copy was removed
    """
    return {
        "wind_bands_hz": [float(f) for f in F_BANDS_HZ],
        "wind_band_resolved": [bool(b) for b in PE_BAND_RESOLVED],
        "wind_band_resolved_hz": [float(F_BANDS_HZ[i]) for i in PE_BAND_IDX],
        "wind_band_resolved_max_hz": PE_BAND_RESOLVED_MAX_HZ,
        "wind_band_unmarched_hz": [float(f) for i, f in enumerate(F_BANDS_HZ)
                                    if i not in PE_BAND_IDX],
        "wind_band_broadcast_above_max": False,
        "wind_band_unmarched_correction_db": 0.0,
    }


@njit(cache=True, fastmath=True)
def _march_energy_nb(A_lo, A_di, A_up, B_lo, B_di, B_up, psi, izb, r_eff, Nr):
    """Jitted batched CNPE march. Returns receiver-band energy e (Nr, M).

    psi (M, N) is the starter (modified in place). A_*/B_* are (M, N) complex
    tridiagonal coefficients. izb are receiver-height indices; r_eff (Nr,) the
    floored range for cylindrical spreading. e[n, a] = mean_{izb} |p|^2 with
    p = psi / sqrt(r_eff[n]).
    """
    M, N = psi.shape
    nb = izb.shape[0]
    e = np.zeros((Nr, M))
    cp = np.empty(N, dtype=np.complex128)
    dp = np.empty(N, dtype=np.complex128)
    rhs = np.empty(N, dtype=np.complex128)
    for a in range(M):
        s = 0.0
        invr = 1.0 / r_eff[0]
        for t in range(nb):
            val = psi[a, izb[t]]
            s += (val.real * val.real + val.imag * val.imag) * invr
        e[0, a] = s / nb
    for n in range(1, Nr):
        invr = 1.0 / r_eff[n]
        for a in range(M):
            for i in range(N):
                v = B_di[a, i] * psi[a, i]
                if i > 0:
                    v += B_lo[a, i] * psi[a, i - 1]
                if i < N - 1:
                    v += B_up[a, i] * psi[a, i + 1]
                rhs[i] = v
            cp[0] = A_up[a, 0] / A_di[a, 0]
            dp[0] = rhs[0] / A_di[a, 0]
            for i in range(1, N):
                m = A_di[a, i] - A_lo[a, i] * cp[i - 1]
                cp[i] = A_up[a, i] / m
                dp[i] = (rhs[i] - A_lo[a, i] * dp[i - 1]) / m
            psi[a, N - 1] = dp[N - 1]
            for i in range(N - 2, -1, -1):
                psi[a, i] = dp[i] - cp[i] * psi[a, i + 1]
            s = 0.0
            for t in range(nb):
                val = psi[a, izb[t]]
                s += (val.real * val.real + val.imag * val.imag) * invr
            e[n, a] = s / nb
    return e


def _band_energy(c_eff_MZ, f_hz, zs, z_max, r_max, z_rec_lo, z_rec_hi,
                 sigma_ground=2.0e5, hz_per_lambda=8.0, dr_per_lambda=2.0,
                 hz_min=0.05, hz_max=4.0, abs_frac=0.30, abs_strength=2.0):
    """Run the batched march for profiles c_eff_MZ (M, *) given on the PE z
    grid; returns (r, e) with e (Nr, M) receiver-band energy. Row 0 of
    c_eff_MZ is taken as the still-air reference by the caller."""
    lam = C0_M_PER_S / f_hz
    hz = float(np.clip(lam / hz_per_lambda, hz_min, hz_max))
    dr = max(lam * dr_per_lambda, hz)
    k0 = 2.0 * np.pi * f_hz / C0_M_PER_S
    Nz = int(np.ceil(z_max / hz)) + 1
    z = np.arange(Nz) * hz
    Nr = int(np.ceil(r_max / dr)) + 1
    r = np.arange(Nr) * dr

    c_eff = c_eff_MZ(z)  # (M, Nz)
    M = c_eff.shape[0]
    m2 = (C0_M_PER_S / c_eff) ** 2 - 1.0
    z_abs = (1.0 - abs_frac) * z_max
    ramp = np.where(z > z_abs, ((z - z_abs) / (abs_frac * z_max)) ** 2, 0.0)
    m2 = m2 + 1j * abs_strength * ramp[None, :]

    inv = 1.0 / (k0 ** 2 * hz ** 2)
    lower = np.full((M, Nz), inv, dtype=np.complex128)
    upper = np.full((M, Nz), inv, dtype=np.complex128)
    diag = np.full((M, Nz), -2.0 * inv, dtype=np.complex128) + m2
    beta = delany_bazley_admittance(f_hz, sigma_ground)
    diag[:, 0] = (-2.0 * inv) + m2[:, 0] + inv * (2.0 * hz * 1j * k0 * beta)
    upper[:, 0] = 2.0 * inv
    lower[:, -1] = inv

    cA = 0.25 - 1j * k0 * dr / 4.0
    cB = 0.25 + 1j * k0 * dr / 4.0
    A_lo = np.ascontiguousarray(cA * lower); A_di = np.ascontiguousarray(1.0 + cA * diag); A_up = np.ascontiguousarray(cA * upper)
    B_lo = np.ascontiguousarray(cB * lower); B_di = np.ascontiguousarray(1.0 + cB * diag); B_up = np.ascontiguousarray(cB * upper)

    psi = np.ascontiguousarray(np.tile(gaussian_starter(z, zs, k0, ground_image=False), (M, 1)))
    izb = np.where((z >= z_rec_lo) & (z <= z_rec_hi))[0].astype(np.int64)
    r_eff = np.maximum(r, dr)
    e = _march_energy_nb(A_lo, A_di, A_up, B_lo, B_di, B_up, psi, izb, r_eff, Nr)
    return r, e


def _azimuth_ceff(u, v, fluid, dx, dz, sx, sy, azimuths, r_max, n_range=24):
    """Build callable z -> (M+1, len(z)) of c_eff; row 0 = still air (c0),
    rows 1..M = per-azimuth range-averaged profiles from the real field."""
    Z, Y, X = u.shape
    zlev = np.arange(Z) * dz
    rs = np.linspace(0.05 * r_max, r_max, n_range)
    M = len(azimuths)
    un_lev = np.zeros((M, Z)); z0v = np.zeros(M)
    for a_i, phi in enumerate(azimuths):
        c, s = np.cos(phi), np.sin(phi)
        ix = np.clip(((sx + rs * c) / dx).astype(int), 0, X - 1)
        iy = np.clip(((sy + rs * s) / dx).astype(int), 0, Y - 1)
        prof = np.full(Z, np.nan)
        for k in range(Z):
            fl = fluid[k, iy, ix] > 0
            if fl.any():
                prof[k] = float((u[k, iy, ix] * c + v[k, iy, ix] * s)[fl].mean())
        valid = np.isfinite(prof)
        if valid.any():
            zv, pv = zlev[valid], prof[valid]
            un_lev[a_i] = np.interp(zlev, zv, pv, left=pv[0], right=pv[-1])
            z0v[a_i] = zv[0]

    def ceff(zq):
        zq = np.asarray(zq, float)
        out = np.empty((M + 1, len(zq)))
        out[0] = C0_M_PER_S
        for a_i in range(M):
            un = np.interp(zq, zlev, un_lev[a_i])
            z0 = max(z0v[a_i], 1e-6)
            un = np.where(zq < z0, un_lev[a_i][0] * (zq / z0), un)
            out[a_i + 1] = C0_M_PER_S + un
        return out
    return ceff


def pe_refraction_band(u, v, fluid, dx, dz, src_xy_m, src_z_m=100.0,
                       n_az=36, r_max_m=4000.0, z_rec_lo=1.5, z_rec_hi=8.0,
                       zmax_pe=1100.0, sigma_ground=2.0e5,
                       r_near=250.0, r_full=900.0, verbose=False):
    """Per-band wind refraction correction field (N_band, Y, X) in dB, aligned
    to F_BANDS_HZ, from the real 3D wind via batched 2.5D PE."""
    Z, Y, X = u.shape
    sx, sy = float(src_xy_m[0]), float(src_xy_m[1])
    azimuths = np.linspace(0.0, 2 * np.pi, n_az, endpoint=False)
    ceff = _azimuth_ceff(u, v, fluid, dx, dz, sx, sy, azimuths, r_max_m)

    # Common range grid for all bands. The wind refraction correction is
    # tapered smoothly from 0 at the source to its full value beyond r_full:
    # refraction physically accumulates with propagation range, so the near
    # field is essentially unrefracted, and the taper also removes the
    # near-source still-air normalization artifact (a spurious deep-shadow ring
    # at the old hard r_min cutoff, on the downwind side, that otherwise
    # dominated the maximum-deviation metric). Band energies are range-smoothed
    # before the ratio to suppress still-air interference-null division spikes.
    DL_LO, DL_HI = -30.0, 8.0
    r_c = np.linspace(0.0, r_max_m, 400)
    dl_by_band = {}
    for bi in PE_BAND_IDX:
        f = float(F_BANDS_HZ[bi])
        r, e = _band_energy(ceff, f, src_z_m, zmax_pe, r_max_m,
                            z_rec_lo, z_rec_hi, sigma_ground=sigma_ground)
        win = max(3, int(round(80.0 / (r[1] - r[0]))))  # ~80 m range smoothing
        ker = np.ones(win) / win
        es = np.convolve(e[:, 0], ker, mode="same")
        dl = np.empty((len(r_c), e.shape[1] - 1))
        for a in range(e.shape[1] - 1):
            ew = np.convolve(e[:, a + 1], ker, mode="same")
            d = 10.0 * np.log10(ew / (es + 1e-30) + 1e-12)
            d = np.clip(d, DL_LO, DL_HI)
            t = np.clip((r - r_near) / max(r_full - r_near, 1.0), 0.0, 1.0)
            d = d * (t * t * (3.0 - 2.0 * t))   # smoothstep near-field taper
            dl[:, a] = np.interp(r_c, r, d)
        dl_by_band[bi] = dl
        if verbose:
            print(f"  PE band {f:6.1f} Hz: dL [{dl.min():+.2f}, {dl.max():+.2f}] dB"
                  f"  Nr={len(r)} win={win}")

    xs = (np.arange(X) + 0.5) * dx
    ys = (np.arange(Y) + 0.5) * dx
    xx, yy = np.meshgrid(xs, ys)
    # As in task5_diffraction: receivers past r_c[-1] would be frozen at the
    # last range sample, so r_max_m must reach the furthest receiver. The clip
    # then only guards floating-point overshoot at the outermost cell.
    rr = np.clip(np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2), r_c[0], r_c[-1])
    az = np.mod(np.arctan2(yy - sy, xx - sx), 2 * np.pi)
    daz = 2 * np.pi / n_az
    a0 = (np.floor(az / daz).astype(int)) % n_az
    a1 = (a0 + 1) % n_az
    wa = (az - a0 * daz) / daz

    refraction_band = np.zeros((len(F_BANDS_HZ), Y, X), dtype=np.float32)
    for bi in range(len(F_BANDS_HZ)):
        # Bands the march did not cover keep a zero correction. Copying the top
        # PE band here would put a 500 Hz wind term on bands that were never
        # solved, and those bands carry most of the A-weighted energy.
        if bi not in dl_by_band:
            continue
        dl = dl_by_band[bi]  # (len(r_c), M)
        d0 = np.zeros_like(rr); d1 = np.zeros_like(rr)
        for a in np.unique(a0):
            m = a0 == a
            d0[m] = np.interp(rr[m], r_c, dl[:, a])
        for a in np.unique(a1):
            m = a1 == a
            d1[m] = np.interp(rr[m], r_c, dl[:, a])
        refraction_band[bi] = ((1 - wa) * d0 + wa * d1).astype(np.float32)
    return refraction_band, F_BANDS_HZ


if __name__ == "__main__":
    import time
    from pathlib import Path
    d = np.load(Path(__file__).resolve().parent.parent / "data" / "slices" / "ANG_90_3d_crop.npz")
    u, v, fluid = d["u"], d["v"], d["fluid"]
    dx = float(d["dx"]); dz = float(d["dz"])
    Z, Y, X = u.shape
    src_xy = ((X // 2) * dx, (Y // 2) * dx)
    print(f"domain {X}x{Y} @ {dx} m, src {src_xy}, easterly inflow (u<0, wind toward -x)")
    t0 = time.time()
    rb, bands = pe_refraction_band(u, v, fluid, dx, dz, src_xy,
                                   n_az=36, r_max_m=4000.0, verbose=True)
    dt = time.time() - t0
    sx, sy = src_xy
    xs = (np.arange(X) + 0.5) * dx; ys = (np.arange(Y) + 0.5) * dx
    bb = rb[2:5].mean(axis=0)  # broadband 125/250/500 average (compare Val B)

    def at(field2d, dirx, rng):
        j = int(np.argmin(np.abs(xs - (sx + dirx * rng))))
        i = int(np.argmin(np.abs(ys - sy)))
        return field2d[i, j]
    print(f"\nwall {dt:.1f}s/source ({36} az x {len(PE_BAND_IDX)} PE bands)")
    for rng in (1500, 2500, 3500):
        print(f"  broadband(125-500Hz) dL @ {rng}m:  downwind(-x) "
              f"{at(bb,-1,rng):+.2f} dB   upwind(+x) {at(bb,+1,rng):+.2f} dB")
    print(f"  broadband dL field range [{bb.min():+.2f}, {bb.max():+.2f}] dB")
    np.save("/tmp/pe_refraction_band.npy", rb)
    print("  saved refraction_band -> /tmp/pe_refraction_band.npy")
