"""Task 3 (Sparse Sensor Wind-Field Reconstruction) sensor generator.

T3 redefinition (2026-05-06), pool rebuilt 2026-07-29: the operational
scenario is a *deployed* network of two physical sensor classes that occupy
disjoint altitude bands:

    - **Rooftop anemometers**: vertically-mounted sonic anemometers placed at
      the top fluid voxel of an urban building, altitude in
      ``Z_ROOFTOP_M`` = [100, 200] m AGL. Identifies fluid cells whose -z
      neighbour is solid (= rooftop edge). The corpus carries only a
      solid/fluid mask, with no building-versus-terrain label, so above the
      class split this is really "top of an obstacle"; in a city whose terrain
      reaches past ``Z_CLASS_SPLIT_M`` some of these sites are hillside rather
      than rooftop.
    - **Corridor anchors**: low-altitude sensors in ``Z_CORRIDOR_M`` =
      [50, 100) m placed along urban canyons or eVTOL pad approach
      corridors. Modelled as fluid cells on horizontal transects (strips)
      through the domain.

Neither class is guaranteed to fill its quota from genuine sites: when a city
has fewer than ``0.7 * N_max`` building tops inside the rooftop band (likely,
since on a ~40 m lattice that band resolves to one or two levels), the class is
padded with ordinary fluid voxels drawn from the *same* band. Those padded
sites are free-air masts, not rooftops. ``pool_strategy_counts`` records
``padded_rooftop`` / ``padded_corridor`` and the derived
``padded_rooftop_frac`` / ``padded_corridor_frac`` per case, the manifest
carries the corpus-level ``pool_padding`` block and
``Task5Dataset.provenance`` the run-level one, so the share is a quotable
number rather than an assumption; ``build_pool`` also warns when padding
passes ``PADDING_WARN_FRACTION`` of a class. This is the price of the disjoint
bands: on the v2 lattice (z0 = 15.168 m, dz = 40.1031 m) the levels are
15.2 / 55.3 / 95.4 / 135.5 / 175.6 m, so ``Z_ROOFTOP_M`` admits iz in {3, 4}
and, since a rooftop needs a solid cell below it, only buildings taller than
about 135 m contribute genuine rooftop sites. The 55 m level where most real
building tops sit belongs to the corridor class.

The two bands used to be [30, 200] m and [50, 150] m, which overlap, so the
"two physical sensor classes" were not a partition at all: on the ~40 m
lattice both collapsed onto the same three or four z indices. They are now
split at ``Z_CLASS_SPLIT_M``, a value inside the old overlap, so each class
keeps a band that is a subset of its originally stated range and no altitude
belongs to both classes.

Determinism (T3-01/T3-08). The candidate pool is a property of the *city
geometry*, not of the run: all cases of a city share one building geometry,
so a deployed network must not be re-randomised per case or per run seed.
``pool_seed_for`` derives the pool RNG seed from the city name with a stable
hash, and every payload records ``pool_seed`` / ``sensor_pool_version`` so a
mixed-generation table cannot recur silently.

Prefix property (T3-04). ``resample_sensors`` no longer draws a fresh random
subset. The pool carries a fixed draw order per strategy and the ``n_s``
subset is the first ``n_s`` entries of that order, so the n=16 network is a
strict subset of the n=64 network and the sweep measures sensor count rather
than layout luck.

Observation noise (T3-06). Sensors report ``value + N(0, sigma_obs^2)`` in
m/s with ``sigma_obs`` supplied by the baseline config (default
``DEFAULT_SIGMA_OBS``). The unit normal draws are indexed by *pool* index
with a case-derived stable seed, so a given sensor reports the same noisy
value at every n_s, for every baseline and every run seed.

Output per case: ``<out_root>/<city>/<case_id>.pt`` containing
    positions_full : (N_max, 3)  [m]     all 1024 candidate positions
    values_full    : (N_max, 3)  [m/s]   noise-free u,v,w at those positions
    grid_idx_full  : (N_max, 3)  int64   (iz, iy, ix) of each sensor voxel
    kind_full      : (N_max,)    int8    0=rooftop, 1=corridor
    mask_default   : (Z, Y, X)   float32 1 at sensor voxels for N_s=64, else 0
    field          : (3, Z, Y, X) float32 ground-truth u,v,w
    fluid          : (Z, Y, X)   float32 1 fluid, 0 solid
    z_coords, y_coords, x_coords : real lattice coordinates [m]
    dx, dz         : floats [m]
    city           : str
    case_id        : str
    pool_seed, pool_seed_scope, sensor_pool_version, pool_strategy_counts
    inflow_angle   : float [deg]
    inflow_speed   : float [m/s]

``resample_sensors(payload, n_s, seed, strategy, sigma_obs)`` returns a dict
with positions/values/mask/grid_idx for exactly the first ``n_s`` sensors of
one of three strategies: ``"rooftop"`` (anemometers only), ``"corridor"``
(corridor anchors only), or ``"mixed"`` (default 70%/30% rooftop/corridor at
every prefix length).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xarray as xr

DX_DEFAULT = 20.0
DZ_DEFAULT = 40.0
N_MAX = 1024
N_DEFAULT = 64
N_S_TIERS = (16, 64, 256)             # canonical sensor-efficiency sweep
SENSOR_STRATEGIES = ("rooftop", "corridor", "mixed")
DEFAULT_STRATEGY = "mixed"

# Altitude classes. The split sits inside the old [50, 150] m overlap so each
# band stays a subset of the range originally stated for its class while the
# two classes stop sharing altitudes.
Z_CLASS_SPLIT_M = 100.0
Z_ROOFTOP_M = (Z_CLASS_SPLIT_M, 200.0)      # upper tier: building-top anemometers
Z_CORRIDOR_M = (50.0, Z_CLASS_SPLIT_M)      # lower tier: canyon / approach anchors
ROOFTOP_FRACTION = 0.7     # 70% of mixed-strategy sensors drawn from rooftops

# UAM-critical evaluation slab, quoted in the manuscript as 50 <= z <= 200 m.
SLAB_Z_M = (50.0, 200.0)

# Observation noise, in m/s. Sensors are anemometers, not exact probes of the
# ground truth; the Kalman baseline's likelihood assumes exactly this sigma.
DEFAULT_SIGMA_OBS = 0.2

# The noise sweep (T3-06) is specified in the plan as {0, 2, 5, 10} percent,
# but the noise model is absolute (m/s), because the Kalman likelihood needs a
# constant sigma and a percentage of the local speed is neither constant nor
# defined where the local speed is zero. The percentages are therefore
# resolved against one stated reference speed rather than the local one:
#
#     sigma = pct * OBS_NOISE_REF_SPEED_MPS
#
# 10 m/s is a nominal reference free stream, not a corpus statistic; the corpus
# inflow tiers are 3 / 6 / 9 m/s, so sigma = 0.2 m/s is 6.7 / 3.3 / 2.2 percent
# of the inflow of the three tiers respectively. The main table is run at
# DEFAULT_SIGMA_OBS, which is exactly the 2 percent point of the sweep.
OBS_NOISE_REF_SPEED_MPS = 10.0
OBS_NOISE_SWEEP_PCT = (0.0, 0.02, 0.05, 0.10)
OBS_NOISE_SWEEP_MPS = tuple(round(p * OBS_NOISE_REF_SPEED_MPS, 6)
                            for p in OBS_NOISE_SWEEP_PCT)   # 0, 0.2, 0.5, 1.0

# A class whose members are mostly padding is not the class its label claims.
# Warn (not fail: a padded pool is still a valid sensor network, it is just not
# a rooftop network) once the padded share crosses this.
PADDING_WARN_FRACTION = 0.5

# Bumped whenever the pool definition changes. Payloads that predate the
# current value are rejected rather than silently mixed into one table.
SENSOR_POOL_VERSION = "2026-07-29.t3-pool-v2"
POOL_SEED_SCOPE = "city"   # the deployed network is fixed by the city geometry


def stable_seed(*parts: object) -> int:
    """Process-independent 32-bit seed from arbitrary string parts.

    ``hash()`` on str is salted per interpreter (PYTHONHASHSEED), so it cannot
    be used for anything that has to reproduce across runs and machines.
    """
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def pool_seed_for(city: str, case_id: str = "",
                  scope: str = POOL_SEED_SCOPE) -> int:
    """Deterministic candidate-pool seed for a case.

    With ``scope="city"`` every case of a city gets the same seed, hence the
    same deployed network, which is what the paper's "deterministic
    operational sensor pool" means. ``scope="case"`` is kept for ablations
    that deliberately want per-case layouts.
    """
    if scope == "city":
        return stable_seed("t3-pool", SENSOR_POOL_VERSION, city)
    if scope == "case":
        return stable_seed("t3-pool", SENSOR_POOL_VERSION, city, case_id)
    raise ValueError(f"Unknown pool seed scope {scope!r}")


def geometry_sha256(fluid: np.ndarray) -> str:
    """Short content hash of a case's solid/fluid geometry.

    The pool is seeded per city, which only yields one deployed network per
    city if every case of that city carries the same geometry. Recording the
    hash makes a violation (a case resampled from a different lattice, say)
    visible in the summary instead of silently producing a second layout.
    """
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(fluid) > 0.5).tobytes()).hexdigest()[:16]


def noise_seed_for(case_id: str, city: str = "") -> int:
    """Deterministic observation-noise seed. Always per case: the noise is a
    property of the measurement, not of the network layout."""
    return stable_seed("t3-obs-noise", SENSOR_POOL_VERSION, city, case_id)


def uniform_spacing(coords: np.ndarray, name: str, rtol: float = 1e-3) -> float:
    """Mean spacing of a lattice axis, with a uniformity check.

    Sensor altitudes, the evaluation slab and every baseline's query grid all
    assume a uniform lattice; a silent mean over a non-uniform axis is how the
    altitude labelling drifted in the first place.
    """
    c = np.asarray(coords, dtype=np.float64)
    if c.size < 2:
        return 0.0
    d = np.diff(c)
    mean = float(d.mean())
    if mean != 0.0 and float(np.abs(d - mean).max()) > rtol * abs(mean):
        raise ValueError(f"axis {name!r} is not uniformly spaced: "
                          f"spacing range [{d.min():.6g}, {d.max():.6g}] m")
    return mean


def altitudes(z_coords: np.ndarray | None, dz: float, Z: int) -> np.ndarray:
    """Altitude [m] of every z index.

    Uses the real lattice coordinates when they are available. The fallback is
    the cell-centre convention ``(i + 0.5) * dz``; the old ``i * dz`` assumed
    the first level sat at z = 0, which is wrong by ~15 m on the v2 corpus and
    is what pushed both sensor classes off their stated bands.
    """
    if z_coords is not None:
        return np.asarray(z_coords, dtype=np.float64).reshape(-1)
    return (np.arange(int(Z), dtype=np.float64) + 0.5) * float(dz)


def band_indices(alt: np.ndarray, band: tuple[float, float],
                 include_hi: bool) -> np.ndarray:
    lo, hi = float(band[0]), float(band[1])
    ok = (alt >= lo) & ((alt <= hi) if include_hi else (alt < hi))
    return np.flatnonzero(ok).astype(np.int64)


def slab_indices(z_coords: np.ndarray | None, dz: float, Z: int,
                 band: tuple[float, float] = SLAB_Z_M) -> tuple[int, int]:
    """Half-open (z0, z1) index range of the documented evaluation slab."""
    alt = altitudes(z_coords, dz, Z)
    idx = band_indices(alt, band, include_hi=True)
    if idx.size == 0:
        # Degenerate lattice (e.g. a synthetic test grid): fall back to the
        # legacy fixed window so the metric still returns something finite.
        return 1, min(8, int(Z))
    return int(idx[0]), int(idx[-1]) + 1


def _rooftop_candidates(fluid: np.ndarray, alt: np.ndarray) -> np.ndarray:
    """Return (K, 3) int indices (iz, iy, ix) of fluid voxels with a solid
    cell directly below and altitude inside ``Z_ROOFTOP_M``."""
    Z, Y, X = fluid.shape
    z_idx = band_indices(alt[:Z], Z_ROOFTOP_M, include_hi=True)
    z_idx = z_idx[z_idx >= 1]           # a rooftop needs a cell below it
    if z_idx.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    is_fluid = fluid > 0.5
    # voxel (z, y, x) is rooftop if fluid here and solid at (z-1, y, x)
    roof = (~is_fluid[:-1]) & is_fluid[1:]          # (Z-1, Y, X), row j -> z=j+1
    keep = np.zeros(Z - 1, dtype=bool)
    keep[z_idx - 1] = True
    roof = roof & keep[:, None, None]
    iz, iy, ix = np.nonzero(roof)
    iz = iz + 1     # because roof[0] corresponds to z=1
    return np.stack([iz, iy, ix], axis=1).astype(np.int64)


def _corridor_candidates(fluid: np.ndarray, alt: np.ndarray,
                         rng: np.random.Generator,
                         n_strips: int = 6) -> np.ndarray:
    """Return (K, 3) fluid-voxel indices along horizontal strips inside
    ``Z_CORRIDOR_M``. Each strip is a (y or x)-aligned line."""
    Z, Y, X = fluid.shape
    z_idx = band_indices(alt[:Z], Z_CORRIDOR_M, include_hi=False)
    if z_idx.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    out = []
    for _ in range(n_strips):
        iz = int(z_idx[rng.integers(0, z_idx.size)])
        axis = int(rng.integers(0, 2))  # 0 -> along x, 1 -> along y
        if axis == 0:
            iy = int(rng.integers(0, Y))
            xs = np.arange(X)
            ys = np.full_like(xs, iy)
            zs = np.full_like(xs, iz)
        else:
            ix = int(rng.integers(0, X))
            ys = np.arange(Y)
            xs = np.full_like(ys, ix)
            zs = np.full_like(ys, iz)
        stack = np.stack([zs, ys, xs], axis=1)
        ok = fluid[stack[:, 0], stack[:, 1], stack[:, 2]] > 0.5
        out.append(stack[ok])
    if not out:
        return np.zeros((0, 3), dtype=np.int64)
    cand = np.concatenate(out, axis=0).astype(np.int64)
    # Strips can cross, and a duplicated sensor is not a second measurement.
    return np.unique(cand, axis=0)


def _band_fill(fluid: np.ndarray, alt: np.ndarray, band: tuple[float, float],
               include_hi: bool, k: int, rng: np.random.Generator,
               exclude: np.ndarray) -> np.ndarray:
    """Draw ``k`` extra fluid voxels inside ``band``, skipping ``exclude``.

    Padding stays inside the class's own altitude band: the old code padded
    the corridor class with voxels from the rooftop band, which is what let a
    "corridor anchor" sit above every rooftop.
    """
    Z, Y, X = fluid.shape
    z_idx = band_indices(alt[:Z], band, include_hi=include_hi)
    if k <= 0 or z_idx.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    pool_mask = np.zeros_like(fluid, dtype=bool)
    pool_mask[z_idx] = fluid[z_idx] > 0.5
    pz, py, px = np.nonzero(pool_mask)
    if pz.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    cand = np.stack([pz, py, px], axis=1).astype(np.int64)
    if exclude.size:
        flat_c = (cand[:, 0] * Y + cand[:, 1]) * X + cand[:, 2]
        flat_e = (exclude[:, 0] * Y + exclude[:, 1]) * X + exclude[:, 2]
        cand = cand[~np.isin(flat_c, flat_e)]
    if cand.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int64)
    k = min(int(k), cand.shape[0])
    return cand[rng.permutation(cand.shape[0])[:k]]


def _select_pool(rooftop: np.ndarray, corridor: np.ndarray, n_max: int,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (grid_idx (n, 3), kind (n,)) with rooftop entries first.

    Class order is preserved on purpose: ``pool_order`` interleaves the two
    class blocks to build the mixed draw order, and it can only do that if it
    can still tell the blocks apart.
    """
    n_roof = min(int(round(ROOFTOP_FRACTION * n_max)), len(rooftop))
    n_corr = min(n_max - n_roof, len(corridor))
    short = n_max - n_roof - n_corr
    if short > 0:
        add_r = min(short, len(rooftop) - n_roof)
        n_roof += add_r; short -= add_r
    if short > 0:
        add_c = min(short, len(corridor) - n_corr)
        n_corr += add_c; short -= add_c
    r_sel = rooftop[rng.permutation(len(rooftop))[:n_roof]] if n_roof > 0 \
        else np.zeros((0, 3), dtype=np.int64)
    c_sel = corridor[rng.permutation(len(corridor))[:n_corr]] if n_corr > 0 \
        else np.zeros((0, 3), dtype=np.int64)
    grid_idx = np.concatenate([r_sel, c_sel], axis=0).astype(np.int64)
    kind = np.concatenate([np.zeros(len(r_sel), dtype=np.int8),
                           np.ones(len(c_sel), dtype=np.int8)], axis=0)
    return grid_idx, kind


def pool_order(kind: np.ndarray, strategy: str = DEFAULT_STRATEGY,
               rooftop_fraction: float = ROOFTOP_FRACTION) -> np.ndarray:
    """Fixed draw order of the pool under one strategy.

    The order is a pure function of the pool, so the first ``n`` entries are
    the n-sensor network and every smaller network is a prefix of every larger
    one. For ``"mixed"`` the two classes are interleaved so that any prefix
    holds the 70/30 split as closely as integer counts allow.
    """
    kind = np.asarray(kind).reshape(-1)
    roof = np.flatnonzero(kind == 0)
    corr = np.flatnonzero(kind == 1)
    if strategy == "rooftop":
        return roof
    if strategy == "corridor":
        return corr
    if strategy != "mixed":
        raise ValueError(f"Unknown strategy {strategy!r}; "
                          f"expected one of {SENSOR_STRATEGIES}")
    f_corr = 1.0 - float(rooftop_fraction)
    order = np.empty(roof.size + corr.size, dtype=np.int64)
    ri = ci = 0
    for j in range(order.size):
        # int(x + 0.5) rather than round(): round() is banker's rounding, so
        # the corridor share would drift at the .5 boundaries.
        want_corr = int((j + 1) * f_corr + 0.5) > ci
        if want_corr and ci < corr.size:
            order[j] = corr[ci]; ci += 1
        elif ri < roof.size:
            order[j] = roof[ri]; ri += 1
        elif ci < corr.size:
            order[j] = corr[ci]; ci += 1
        else:                                   # pragma: no cover - unreachable
            order = order[:j]
            break
    return order


def _extract_values(field: np.ndarray, grid_idx: np.ndarray) -> np.ndarray:
    iz, iy, ix = grid_idx[:, 0], grid_idx[:, 1], grid_idx[:, 2]
    return np.stack([field[0, iz, iy, ix], field[1, iz, iy, ix],
                     field[2, iz, iy, ix]], axis=1).astype(np.float32)


def _positions_m(grid_idx: np.ndarray, dx: float, dz: float,
                 z_coords: np.ndarray | None = None,
                 y_coords: np.ndarray | None = None,
                 x_coords: np.ndarray | None = None) -> np.ndarray:
    """Sensor positions in metres, read off the real lattice coordinates.

    ``z = index * dz`` assumed the first lattice level sat at z = 0. It does
    not: the v2 modal lattice centres its first level at 15.17 m, so every
    advertised altitude was low by that offset and both sensor classes ended
    up outside their stated bands.
    """
    iz, iy, ix = grid_idx[:, 0], grid_idx[:, 1], grid_idx[:, 2]
    Z = int(iz.max()) + 1 if iz.size else 1
    alt = altitudes(z_coords, dz, max(Z, 1))
    z = alt[iz].astype(np.float32)
    if y_coords is not None:
        yv = np.asarray(y_coords, dtype=np.float64).reshape(-1)
        y = (yv[iy] - yv[0]).astype(np.float32)
    else:
        y = iy.astype(np.float32) * dx
    if x_coords is not None:
        xv = np.asarray(x_coords, dtype=np.float64).reshape(-1)
        x = (xv[ix] - xv[0]).astype(np.float32)
    else:
        x = ix.astype(np.float32) * dx
    return np.stack([x, y, z], axis=1).astype(np.float32)


def check_pool_version(payload: dict) -> None:
    """Reject payloads written by an older sensor-pool definition.

    Task 3's headline table was once assembled from two pool generations at
    once (T3-01). Failing loudly here is the cheapest guarantee that it cannot
    happen again.
    """
    got = payload.get("sensor_pool_version")
    if got != SENSOR_POOL_VERSION:
        raise RuntimeError(
            f"sensor payload was written by pool version {got!r} but this code "
            f"is {SENSOR_POOL_VERSION!r}. Regenerate the cache with "
            f"`python -m data.task3_sensors --index <index.json> --out <cache>` "
            f"before evaluating; mixing pool generations invalidates the table.")


def build_pool(field: np.ndarray, fluid: np.ndarray, city: str, case_id: str,
               dx: float = DX_DEFAULT, dz: float = DZ_DEFAULT,
               z_coords: np.ndarray | None = None,
               y_coords: np.ndarray | None = None,
               x_coords: np.ndarray | None = None,
               n_max: int = N_MAX, n_default: int = N_DEFAULT,
               pool_seed_scope: str = POOL_SEED_SCOPE,
               run_seed: int = 0) -> dict:
    """Build the deterministic operational pool payload for one case.

    Split out of ``generate_for_case`` so the pool definition can be exercised
    on synthetic arrays without a NetCDF corpus.
    """
    Z, Y, X = fluid.shape
    if z_coords is not None:
        dz = uniform_spacing(z_coords, "z") or dz
    if x_coords is not None:
        dx = uniform_spacing(x_coords, "x") or dx
    alt = altitudes(z_coords, dz, Z)

    # The pool is a property of the city geometry, not of the run seed: every
    # case of a city must see the same deployed network.
    p_seed = pool_seed_for(city, case_id, pool_seed_scope)
    rng = np.random.default_rng(p_seed)

    rooftop = _rooftop_candidates(fluid, alt)
    corridor = _corridor_candidates(fluid, alt, rng)
    n_pad_roof = n_pad_corr = 0
    n_roof_want = int(round(ROOFTOP_FRACTION * n_max))
    if len(rooftop) < n_roof_want:
        extra = _band_fill(fluid, alt, Z_ROOFTOP_M, True,
                           n_roof_want - len(rooftop), rng, rooftop)
        n_pad_roof = len(extra)
        rooftop = np.concatenate([rooftop, extra], axis=0) if len(extra) \
            else rooftop
    n_corr_want = n_max - min(len(rooftop), n_roof_want)
    if len(corridor) < n_corr_want:
        extra = _band_fill(fluid, alt, Z_CORRIDOR_M, False,
                           n_corr_want - len(corridor), rng, corridor)
        n_pad_corr = len(extra)
        corridor = np.concatenate([corridor, extra], axis=0) if len(extra) \
            else corridor

    grid_full, kind_full = _select_pool(rooftop, corridor, n_max, rng)
    positions_full = _positions_m(grid_full, dx, dz, z_coords, y_coords, x_coords)
    values_full = _extract_values(field, grid_full)

    # Default mask is the canonical mixed-strategy prefix of length n_default,
    # i.e. exactly what resample_sensors(n_default, "mixed") selects.
    order = pool_order(kind_full, DEFAULT_STRATEGY)
    dflt = grid_full[order[:n_default]]
    mask_default = np.zeros((Z, Y, X), dtype=np.float32)
    if len(dflt):
        mask_default[dflt[:, 0], dflt[:, 1], dflt[:, 2]] = 1.0

    n_roof_sel = int((kind_full == 0).sum())
    n_corr_sel = int((kind_full == 1).sum())
    # What the disjoint-band constraint costs the "rooftop anemometer" label,
    # in numbers the paper can quote. Z_ROOFTOP_M starts at Z_CLASS_SPLIT_M so
    # that the two classes do not share altitudes, and on a ~40 m lattice that
    # leaves the rooftop class one or two levels; every genuine building top
    # below the split is out of the class and the quota is made up with
    # ordinary fluid voxels from the same band, i.e. free-air masts. The share
    # of the class that is padding is the honest version of "rooftop".
    n_genuine_roof = max(n_roof_sel - int(n_pad_roof), 0)
    n_genuine_corr = max(n_corr_sel - int(n_pad_corr), 0)
    strategy_counts = {"rooftop": n_roof_sel,
                       "corridor": n_corr_sel,
                       "padded_rooftop": int(n_pad_roof),
                       "padded_corridor": int(n_pad_corr),
                       "genuine_rooftop": n_genuine_roof,
                       "genuine_corridor": n_genuine_corr,
                       "padded_rooftop_frac": round(
                           float(n_pad_roof) / n_roof_sel, 6) if n_roof_sel else 0.0,
                       "padded_corridor_frac": round(
                           float(n_pad_corr) / n_corr_sel, 6) if n_corr_sel else 0.0}
    if strategy_counts["padded_rooftop_frac"] > PADDING_WARN_FRACTION:
        import warnings
        warnings.warn(
            f"{city}/{case_id}: {strategy_counts['padded_rooftop_frac']:.1%} of "
            f"the rooftop class is padding, i.e. free-air voxels in "
            f"{Z_ROOFTOP_M} m with no building below them. The class label is "
            f"'rooftop anemometer' but the band excludes every building top "
            f"under {Z_CLASS_SPLIT_M:g} m; quote pool_strategy_counts rather "
            f"than the label.", stacklevel=2)
    # One seed per city only gives one network per city if the cases of that
    # city really share a geometry. The Shanghai corpus once spanned two
    # lattices, so record the geometry a pool was built on and let the summary
    # count distinct values instead of assuming it.
    geometry_sha = geometry_sha256(fluid)
    payload = {
        "positions_full": torch.from_numpy(positions_full),
        "values_full": torch.from_numpy(values_full),
        "grid_idx_full": torch.from_numpy(grid_full),
        "kind_full": torch.from_numpy(kind_full.astype(np.int8)),
        "mask_default": torch.from_numpy(mask_default),
        "field": torch.from_numpy(field.astype(np.float32)),
        "fluid": torch.from_numpy(fluid.astype(np.float32)),
        "dx": float(dx), "dz": float(dz),
        "city": str(city), "case_id": str(case_id),
        "inflow_angle": 0.0, "inflow_speed": 0.0,
        "n_default": int(n_default), "n_max": int(n_max),
        "sensor_pool_version": SENSOR_POOL_VERSION,
        "pool_seed": int(p_seed), "pool_seed_scope": str(pool_seed_scope),
        "run_seed": int(run_seed),
        "pool_strategy_counts": strategy_counts,
        "geometry_sha256": geometry_sha,
        "z_bands_m": {"rooftop": list(Z_ROOFTOP_M),
                      "corridor": list(Z_CORRIDOR_M)},
    }
    if z_coords is not None:
        payload["z_coords"] = torch.from_numpy(
            np.asarray(z_coords, dtype=np.float32))
    if y_coords is not None:
        payload["y_coords"] = torch.from_numpy(
            np.asarray(y_coords, dtype=np.float32))
    if x_coords is not None:
        payload["x_coords"] = torch.from_numpy(
            np.asarray(x_coords, dtype=np.float32))
    return payload


def generate_for_case(nc_path: Path, out_path: Path, seed: int,
                      dx: float = DX_DEFAULT, dz: float = DZ_DEFAULT,
                      n_max: int = N_MAX, n_default: int = N_DEFAULT,
                      meta: dict | None = None,
                      target_grid: dict | None = None,
                      pool_seed_scope: str = POOL_SEED_SCOPE) -> dict:
    if out_path.exists():
        # Resume. Payloads are written atomically below, so a file that exists
        # here is complete. This lets an interrupted regeneration continue, and
        # makes an overlapping driver phase D merely redundant instead of a
        # concurrent rewrite of the same file. A payload from an older pool
        # definition is discarded rather than resumed.
        try:
            done = torch.load(out_path, map_location="cpu", weights_only=False)
            check_pool_version(done)
            kind = done["kind_full"].numpy()
            # Padded counts come from the payload, not recomputed: a resumed
            # case must land the same manifest fields as a freshly written one,
            # otherwise provenance() under-reports padding for half the corpus.
            counts = done.get("pool_strategy_counts", {}) or {}
            return {"case_id": done["case_id"], "city": done["city"],
                    "inflow_angle": done["inflow_angle"],
                    "inflow_speed": done["inflow_speed"],
                    "n_rooftop": int((kind == 0).sum()),
                    "n_corridor": int((kind == 1).sum()),
                    "n_padded_rooftop": int(counts.get("padded_rooftop", 0)),
                    "n_padded_corridor": int(counts.get("padded_corridor", 0)),
                    "pool_seed": int(done.get("pool_seed", -1)),
                    "geometry_sha256": done.get("geometry_sha256", ""),
                    "sensor_pool_version": done.get("sensor_pool_version"),
                    "out": str(out_path), "resumed": True}
        except Exception:
            out_path.unlink(missing_ok=True)

    with xr.open_dataset(nc_path) as ds:
        resample_info = None
        if target_grid is not None:
            shape = (int(ds.sizes["z"]), int(ds.sizes["y"]), int(ds.sizes["x"]))
            if shape != target_grid["_shape"]:
                # Off-lattice case: resample onto the corpus-modal grid. See
                # canonical_grid for why this is a resample and not a crop.
                #
                # Target nodes can sit marginally outside the source range: the
                # two lattices cover the same box but their node centres differ,
                # e.g. the modal lattice's first level is centred at 15.17 m
                # while this one starts at 24.34 m. Rather than leave those as
                # NaN (6.6 percent of the volume, which then poisons the POD
                # prior), the target coordinates are clamped into the source
                # range before interpolating, i.e. edge-clamped extrapolation,
                # and the affected fraction is recorded in the manifest.
                clamped = {}
                sel = {}
                for c in ("z", "y", "x"):
                    src = ds[c].values
                    tgt = target_grid[c]
                    lo, hi = float(src.min()), float(src.max())
                    sel[c] = np.clip(tgt, lo, hi)
                    clamped[c] = int(((tgt < lo) | (tgt > hi)).sum())
                ds = ds.interp(z=sel["z"], y=sel["y"], x=sel["x"], method="linear")
                ds = ds.assign_coords(z=target_grid["z"], y=target_grid["y"],
                                      x=target_grid["x"])
                n_t = [len(target_grid[c]) for c in ("z", "y", "x")]
                frac = 1.0 - np.prod([(n_t[i] - list(clamped.values())[i]) / n_t[i]
                                      for i in range(3)])
                resample_info = {"resampled_from": list(shape),
                                 "clamped_nodes": clamped,
                                 "clamped_volume_frac": round(float(frac), 5)}
        u = ds["u_avg_u"].values.astype("float32")
        v = ds["u_avg_v"].values.astype("float32")
        w = ds["u_avg_w"].values.astype("float32")
        fluid = ds["fluid"].values.astype("float32") if "fluid" in ds \
            else np.ones_like(u)
        city = str(ds.attrs.get("city", nc_path.parent.name))
        wind_angle = float(ds.attrs.get("wind_angle_deg",
                                        ds.attrs.get("wind_direction", 0.0)))
        wind_speed = float(ds.attrs.get("wind_speed_mps",
                                        ds.attrs.get("wind_speed", 10.0)))
        # Real lattice coordinates. After the off-lattice branch above the
        # dataset already carries the modal grid, so target_grid and ds agree;
        # target_grid is preferred because it is the corpus-wide reference.
        coords = None
        if target_grid is not None:
            coords = {c: np.asarray(target_grid[c], dtype=np.float64)
                      for c in ("z", "y", "x")}
        elif all(c in ds.coords for c in ("z", "y", "x")):
            coords = {c: np.asarray(ds[c].values, dtype=np.float64)
                      for c in ("z", "y", "x")}
    # Index metadata (from build_index.py) is authoritative: the v2 corpus
    # encodes speed/scenario in the slot directory, not in nc attrs, and
    # case stems collide across slots.
    meta = meta or {}
    city = str(meta.get("city", city))
    wind_angle = float(meta.get("wind_direction", wind_angle))
    wind_speed = float(meta.get("wind_speed", wind_speed))
    case_id = str(meta.get("case_id", nc_path.stem))
    field = np.stack([u, v, w], axis=0)
    Z, Y, X = fluid.shape

    z_coords = coords["z"] if coords is not None else None
    y_coords = coords["y"] if coords is not None else None
    x_coords = coords["x"] if coords is not None else None

    payload = build_pool(field=field, fluid=fluid, city=city, case_id=case_id,
                         dx=dx, dz=dz, z_coords=z_coords, y_coords=y_coords,
                         x_coords=x_coords, n_max=n_max, n_default=n_default,
                         pool_seed_scope=pool_seed_scope, run_seed=seed)
    payload["inflow_angle"] = wind_angle
    payload["inflow_speed"] = wind_speed
    strategy_counts = payload["pool_strategy_counts"]
    p_seed = int(payload["pool_seed"])
    n_pad_roof = strategy_counts["padded_rooftop"]
    n_pad_corr = strategy_counts["padded_corridor"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)   # atomic: never expose a half-written payload
    info = {"case_id": case_id, "city": city,
            "inflow_angle": wind_angle, "inflow_speed": wind_speed,
            "n_rooftop": strategy_counts["rooftop"],
            "n_corridor": strategy_counts["corridor"],
            "n_padded_rooftop": n_pad_roof, "n_padded_corridor": n_pad_corr,
            "pool_seed": int(p_seed),
            "geometry_sha256": str(payload["geometry_sha256"]),
            "sensor_pool_version": SENSOR_POOL_VERSION,
            "out": str(out_path)}
    if resample_info is not None:
        info.update(resample_info)
    return info


def observation_noise(payload: dict, sigma_obs: float) -> np.ndarray:
    """(N_max, 3) additive observation noise in m/s for the whole pool.

    Indexed by *pool* index and seeded from the case identity, so a given
    sensor reports the same perturbed value at every n_s, under every
    strategy, for every baseline and every run seed. That is what keeps the
    n=16 network a true sub-network of n=64 at the observation level and not
    only at the layout level.
    """
    n_max = int(payload["values_full"].shape[0])
    if sigma_obs <= 0.0:
        return np.zeros((n_max, 3), dtype=np.float32)
    rng = np.random.default_rng(noise_seed_for(str(payload.get("case_id", "")),
                                               str(payload.get("city", ""))))
    return (rng.standard_normal((n_max, 3)) * float(sigma_obs)).astype(np.float32)


def resample_sensors(payload: dict, n_s: int, seed: int = 0,
                     strategy: str = DEFAULT_STRATEGY,
                     sigma_obs: float = DEFAULT_SIGMA_OBS) -> dict:
    """Take the ``n_s``-sensor network of the requested strategy.

    Args:
        payload: per-case dict loaded from ``<city>/<case_id>.pt``.
        n_s: number of sensors. Locked to the canonical tier
            ``{16, 64, 256, 1024}`` for the standard benchmark; smaller or
            non-tier values are accepted but emit a soft warning.
        seed: retained for call-site compatibility and recorded in the result.
            It no longer perturbs the layout: the network is the deterministic
            pool prefix, so the sweep and the seed-to-seed spread measure
            sensor count and model variance rather than layout luck.
        strategy: one of ``"rooftop"``, ``"corridor"``, ``"mixed"``.
        sigma_obs: observation-noise standard deviation in m/s.

    Returns dict with positions / values / values_clean / grid_idx / kind /
    mask / n_s / n_s_requested / strategy / sigma_obs / class counts.
    """
    if strategy not in SENSOR_STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; "
                          f"expected one of {SENSOR_STRATEGIES}")
    check_pool_version(payload)
    if n_s not in (*N_S_TIERS, N_MAX):
        import warnings
        warnings.warn(f"n_s={n_s} is off-tier; standard sweep uses "
                       f"{N_S_TIERS} for cross-baseline comparison.",
                       stacklevel=2)
    grid_full = payload["grid_idx_full"].numpy()
    pos_full = payload["positions_full"].numpy()
    val_full = payload["values_full"].numpy()
    kind_full = payload["kind_full"].numpy()

    order = pool_order(kind_full, strategy)
    if order.size == 0:
        raise ValueError(f"strategy={strategy!r}: no candidates found in pool")
    sel = order[:int(n_s)]
    noise = observation_noise(payload, sigma_obs)

    grid_sub = grid_full[sel]
    pos_sub = pos_full[sel]
    val_sub = (val_full[sel] + noise[sel]).astype(np.float32)
    kind_sub = kind_full[sel]
    Z, Y, X = payload["field"].shape[-3:]
    mask = np.zeros((Z, Y, X), dtype=np.float32)
    mask[grid_sub[:, 0], grid_sub[:, 1], grid_sub[:, 2]] = 1.0
    return {
        "positions": torch.from_numpy(pos_sub),
        "values": torch.from_numpy(val_sub),
        "values_clean": torch.from_numpy(val_full[sel].astype(np.float32)),
        "grid_idx": torch.from_numpy(grid_sub),
        "kind": torch.from_numpy(kind_sub.astype(np.int8)),
        "mask": torch.from_numpy(mask),
        # n_s is what the network actually has; n_s_requested is the sweep
        # tier that was asked for. The two differ when a strategy's class is
        # smaller than the tier, and a silently truncated tier is exactly the
        # kind of thing that must not be reported as if it were the tier.
        "n_s": int(sel.size),
        "n_s_requested": int(n_s),
        "strategy": strategy,
        "sigma_obs": float(sigma_obs),
        "seed": int(seed),
        "n_rooftop": int((kind_sub == 0).sum()),
        "n_corridor": int((kind_sub == 1).sum()),
        "pool_seed": int(payload.get("pool_seed", -1)),
        "sensor_pool_version": str(payload.get("sensor_pool_version", "")),
    }


def padding_summary(cases: Sequence[dict]) -> dict:
    """Corpus-level share of each sensor class that is band padding.

    ``cases`` are manifest entries (or any dicts carrying ``n_rooftop`` /
    ``n_padded_rooftop``). ``padded_rooftop_frac`` is the fraction of sensors
    labelled "rooftop anemometer" that are in fact ordinary fluid voxels in the
    rooftop band, displaced there by the disjoint-band constraint rather than
    sitting on a building. It is the number to quote next to the "rooftop
    anemometers" wording, and it is 0 only if every city has at least
    ``0.7 * N_max`` building tops above ``Z_CLASS_SPLIT_M``.
    """
    tot = {k: 0 for k in ("n_rooftop", "n_corridor",
                          "n_padded_rooftop", "n_padded_corridor")}
    for c in cases:
        for k in tot:
            tot[k] += int(c.get(k, 0) or 0)
    def _frac(pad: int, total: int) -> float:
        return round(float(pad) / total, 6) if total else 0.0
    return {
        "n_rooftop": tot["n_rooftop"], "n_corridor": tot["n_corridor"],
        "n_padded_rooftop": tot["n_padded_rooftop"],
        "n_padded_corridor": tot["n_padded_corridor"],
        "padded_rooftop_frac": _frac(tot["n_padded_rooftop"], tot["n_rooftop"]),
        "padded_corridor_frac": _frac(tot["n_padded_corridor"], tot["n_corridor"]),
        "rooftop_band_m": list(Z_ROOFTOP_M),
        "corridor_band_m": list(Z_CORRIDOR_M),
        "note": ("padded sites are fluid voxels inside the class band with no "
                 "building below them; the disjoint-band constraint excludes "
                 f"every building top under {Z_CLASS_SPLIT_M:g} m from the "
                 "rooftop class"),
    }


def canonical_grid(cases: Sequence[dict]) -> dict:
    r"""Pick the corpus-modal lattice and return its z/y/x coordinate vectors.

    The Shanghai v2 corpus is NOT on a single lattice. 125 cases sit on
    872 x 1122 at 40.1031 m with the first level centred at z = 15.168 m, while
    the 18 cases of the u06 annual block (plus two u06_summer directions) sit on
    882 x 1135 at 39.6488 m with z0 = 24.342 m. Both cover the *same* physical
    box (about 34.95 x 44.98 km): FluidX3D picks the lattice node count from the
    memory available to the run, so a configuration change mid-campaign shifts
    the spacing by about 1.1 percent.

    Task 1 never noticed because its configs crop to a fixed 384 x 384 index
    window, but Task 3 stacks whole fields into a POD/EnKF prior and dies with
    "all input arrays must have the same shape". Cropping is the wrong repair:
    the grids are not offset, they are differently sampled over the same extent,
    so cases off the modal lattice are resampled onto it instead.
    """
    from collections import Counter
    shapes: Counter = Counter()
    example: dict = {}
    for e in cases:
        with xr.open_dataset(e["path"]) as ds:
            key = (int(ds.sizes["z"]), int(ds.sizes["y"]), int(ds.sizes["x"]))
        shapes[key] += 1
        example.setdefault(key, e["path"])
    key, n = shapes.most_common(1)[0]
    with xr.open_dataset(example[key]) as ds:
        grid = {c: ds[c].values.copy() for c in ("z", "y", "x")}
    grid["_shape"] = key
    grid["_n_on_lattice"] = n
    grid["_n_total"] = len(cases)
    grid["_variants"] = {str(k): v for k, v in shapes.items()}
    return grid


def generate_from_index(index_path: Path, out_root: Path, seed: int = 0,
                        dx: float | None = None, dz: float | None = None,
                        n_default: int = N_DEFAULT, n_max: int = N_MAX,
                        pool_seed_scope: str = POOL_SEED_SCOPE) -> list[dict]:
    with index_path.open() as f:
        idx = json.load(f)
    cases = idx["cases"]

    grid = canonical_grid(cases)
    if len(grid["_variants"]) > 1:
        print(f"[t3] corpus spans {len(grid['_variants'])} lattices {grid['_variants']}; "
              f"resampling onto the modal one {grid['_shape']} "
              f"({grid['_n_on_lattice']}/{grid['_n_total']} cases already on it)")
    # Spacing comes from the data, never from the legacy DX_DEFAULT/DZ_DEFAULT
    # constants: those describe the retired 20 m paper grid and would put every
    # sensor position at half its true horizontal offset on the 40 m v2 corpus.
    if dx is None:
        dx = uniform_spacing(grid["x"], "x")
    if dz is None:
        dz = uniform_spacing(grid["z"], "z")
    print(f"[t3] grid spacing from data: dx={dx:.4f} m, dz={dz:.4f} m, "
          f"z0={float(grid['z'][0]):.4f} m")

    results = []
    for entry in cases:
        out_path = out_root / entry["city"] / \
            f"{entry.get('case_id', Path(entry['path']).stem)}.pt"
        info = generate_for_case(Path(entry["path"]), out_path,
                                 seed=seed, dx=dx, dz=dz,
                                 n_max=n_max, n_default=n_default,
                                 meta=entry, target_grid=grid,
                                 pool_seed_scope=pool_seed_scope)
        info["nc_path"] = entry["path"]
        results.append(info)
    manifest = out_root / "task5_manifest.json"
    manifest.write_text(json.dumps({
        "cases": results, "seed": seed,
        # Corpus-level cost of the disjoint altitude bands, so the paper can
        # quote the padded share instead of implying every rooftop sensor sits
        # on a building.
        "pool_padding": padding_summary(results),
        "n_default": n_default, "n_max": n_max,
        "dx": dx, "dz": dz, "z0": float(grid["z"][0]),
        "lattice": list(grid["_shape"]),
        "lattice_variants": grid["_variants"],
        "sensor_pool_version": SENSOR_POOL_VERSION,
        "pool_seed_scope": pool_seed_scope,
        "z_bands_m": {"rooftop": list(Z_ROOFTOP_M),
                      "corridor": list(Z_CORRIDOR_M)},
        "slab_z_m": list(SLAB_Z_M),
        "obs_noise": {"model": "additive gaussian per sensor per case",
                      "units": "m/s", "default_sigma": DEFAULT_SIGMA_OBS,
                      "seed_scope": "case_id",
                      # The sweep the plan states in percent, resolved once
                      # here so no baseline has to invent a reference speed.
                      "sweep_sigma_mps": list(OBS_NOISE_SWEEP_MPS),
                      "sweep_pct_of_reference": list(OBS_NOISE_SWEEP_PCT),
                      "reference_speed_mps": OBS_NOISE_REF_SPEED_MPS},
    }, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    # Default None: spacing is read from the NetCDF coordinates. The
    # DX_DEFAULT/DZ_DEFAULT constants describe the retired 20 m paper grid.
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--dz", type=float, default=None)
    ap.add_argument("--n-default", type=int, default=N_DEFAULT)
    ap.add_argument("--n-max", type=int, default=N_MAX)
    ap.add_argument("--pool-seed-scope", type=str, default=POOL_SEED_SCOPE,
                    choices=("city", "case"))
    a = ap.parse_args()
    r = generate_from_index(a.index, a.out, a.seed, a.dx, a.dz,
                            a.n_default, a.n_max, a.pool_seed_scope)
    print(json.dumps({"cases_written": len(r)}, indent=2))
