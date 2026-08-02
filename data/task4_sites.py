"""Task 4 vertiport candidate generator (site set + operational-availability label).

One LAAT slot (``city`` + inflow ``slot``, e.g. Shanghai / ``u06_summer``) is
solved by the LBM-LES at 16 inflow directions (``ANG_0`` .. ``ANG_337.5``).
Task 4 uses all of them:

    * A single candidate set of ``M`` rooftop sites is drawn ONCE per
      ``(city, slot)`` and re-used by all 16 sibling directions, so the same
      physical rooftop is the same document in every sibling query. The
      previous generator re-seeded per case, which made the 16 directional
      solves refer to 16 disjoint site sets and therefore made any
      cross-direction aggregation impossible.
    * The LABEL is wind-rose-weighted operational availability, computed from
      all 16 REAL directional solves by marching an approach/departure surface
      and gating it on crosswind / tailwind / vertical-wind / gust limits. It
      is a max-of-thresholds functional over a 3D corridor, so it is not a
      monotone function of the four per-site point scalars the models consume.
    * The FEATURES a model sees come from ONE observed direction only, plus
      sensor noise. Each of the 16 sibling cases is therefore a distinct query
      ("from a single observed inflow, rank sites by their all-direction
      availability") over a shared document set and a shared label.

Query definition
    one query == one index case == ``(city, slot, observed wind_direction)``.

Per-site features (observed direction only, then 20 percent sensor noise)
    avail_margin      : (u_avail - |U_h| at the pad) / u_avail, clipped to
                        [0, 1]; 1 = calm pad, 0 = pad at or above the ceiling
    gust_intensity    : sigma_u / gust_threshold, sigma_u = sqrt(2/3 TKE)
                        (G13 gust proxy from mean + TKE), capped at 1.5
    approach_turb     : mean TKE in the approach cylinder above the pad
    climb_energy      : 0.5 mean(|U_h|^2) + mean(|w|)^2 over the climb column

Label (shared by all sibling directions of a slot)
    availability = sum_a rose[a] * 1[site operable under direction a]
    site operable under direction a  iff  ANY of the 8 candidate approach
    headings is flyable under solve a.

    The rose defaults to UNIFORM weights, i.e. every solved sector counts the
    same. A single city's climatology weighting every city (the retired
    default) makes the cross-city column's label a Shanghai statement about
    Hong Kong; uniform weights are neutral. The Shanghai climatology survives
    as an opt-in sensitivity variant (``cfg['wind_rose'] = 'shanghai'``) and
    the choice is stamped into the label constants, so the two caches cannot
    be confused for one another.

Because a slot's label is shared by its 16 sibling queries, the split that
uses this cache must hold out whole ``(city, slot)`` groups; see the ``SO``
split in ``data/task4_dataset.py``.

Output (one ``.pt`` per index case)
    coords          : (M, 3) float32 [m]        - candidate anchor positions
    site_idx        : (M, 3) int64              - (z, y, x) grid indices
    features        : (M, 4) float32            - noisy, model-visible
    features_clean  : (M, 4) float32            - diagnostics only
    gt_score        : (M,)   float32 in [0, 1]  - == availability (ranking target)
    availability    : (M,)   float32 in [0, 1]
    operable        : (M, A) bool               - per-direction operability
    city / slot / wind_direction / case_id / seed / meta

``meta['gate_attribution']`` records, per slot, how many approach legs each
operational gate rejected, so a rerun log says whether the wind gates bind at
all or whether the label is just geometric obstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

# The gust ceiling is the SAME operational threshold Task 2 labels with, so it
# is imported rather than restated: two literals in two files is how the two
# tasks quietly start describing different aircraft (G13).
from data.task2_synthetic import SUSTAINED_OPERATIONAL_MPS


# -- provenance --------------------------------------------------------------
# Bumped whenever the label definition changes. ``Task4Dataset`` refuses to
# load a cache whose stamp does not match, so a manifest built by a retired
# label generator fails loudly instead of silently producing a different
# benchmark (T4-02 / H2: the shipped runs were produced by a label that no
# longer exists in this file).
#   v2 -> v3: the wind rose defaults to uniform weights (the Shanghai
#             climatology is now an opt-in variant) and every payload carries
#             per-gate attribution counters.
LABEL_FN_NAME = "windrose_weighted_approach_availability"
LABEL_SCHEMA_VERSION = 3
MANIFEST_NAME = "task4_manifest.json"


# -- site-set constants ------------------------------------------------------
DEFAULT_M_SITES = 200
CORE_HALF_KM = 5.0                 # central 10x10 km core of the domain
ROOFTOP_Z_MIN_M = 40.0
ROOFTOP_Z_MAX_M = 120.0

# -- feature constants -------------------------------------------------------
U_AVAIL_MPS = 10.0                 # operational ceiling used by feature 0
GUST_THRESHOLD_MPS = 3.0           # sigma_u scale used by feature 1
# 80 m rather than the legacy 50 m: on the 40 m v2 lattice a 50 m radius
# rounds to a single cell, i.e. the "cylinder" would be one column. 80 m is
# two cells and is stated as such rather than silently sub-resolved (T4-05).
APPROACH_RADIUS_M = 80.0
APPROACH_HEIGHT_M = 80.0
CLIMB_HEIGHT_M = 100.0
FEATURE_NOISE_STD = 0.20           # sensor noise as a fraction of the
                                   # per-criterion dispersion across sites

# -- label constants ---------------------------------------------------------
# Approach/departure surface geometry. ICAO Annex 14 Vol. II and FAA
# EB-105 both specify an 8:1 approach-departure surface for vertiports; we
# march the surface centreline out to 200 m horizontally, which is 25 m of
# climb at 8:1 and covers the final segment where building wakes dominate.
#
# HONEST LIMIT: 25 m of climb is 0.625 cells on the 40 m lattice, so after
# rounding the marched corridor is a horizontal ray at pad height for its whole
# length. The slope is therefore NOT resolved at this resolution and the paper
# must not claim a resolved 8:1 approach surface; what the label actually gates
# is a horizontal 200 m corridor at pad height, on 8 headings. The constant is
# kept (and stamped) so a finer lattice resolves it without a label redefinition.
APPROACH_SLOPE = 8.0               # 8:1 horizontal:vertical
APPROACH_LENGTH_M = 200.0
N_APPROACH_HEADINGS = 8            # 8 candidate headings, 45 deg apart

# Operational gates applied along the corridor. A leg is flyable only if
# EVERY sampled point satisfies all four; a site is operable under a given
# solve if ANY of the 8 headings is flyable.
#   - 4.6 m/s (9 kt) crosswind: the demonstrated-crosswind figure quoted for
#     current eVTOL vertiport operations; also the FAA EB-105 crosswind
#     planning value for the smallest vertiport design group.
#   - 2.6 m/s (5 kt) tailwind: the standard rotorcraft/vertiport tailwind
#     limit on an instrument approach (ICAO PANS-OPS Vol. II).
#   - 2.5 m/s vertical wind: sustained updraught/downdraught the descent
#     profile of a small eVTOL can absorb without exceeding its commanded
#     descent rate. Measured caveat: on the corpus this gate rejects
#     essentially no legs (the time-averaged |w| in a horizontal corridor at
#     pad height rarely approaches 2.5 m/s), so it is a stated limit rather
#     than a binding one. It is kept because dropping a documented
#     airworthiness limit because it did not bind would misdescribe the
#     procedure; ``gate_attribution`` reports exactly how often it fires.
#   - 7.6 m/s gust proxy: the same 17 mph UAM sustained-wind operational
#     threshold used by the Task 2 label (Vascik and Hansman 2018), imported
#     from data/task2_synthetic.SUSTAINED_OPERATIONAL_MPS, applied to the G13
#     gust proxy |U_h| + 2 sigma_u with sigma_u = sqrt(2 TKE / 3).
CROSSWIND_LIMIT_MPS = 4.6
TAILWIND_LIMIT_MPS = 2.6
VERTICAL_LIMIT_MPS = 2.5
GUST_LIMIT_MPS = float(SUSTAINED_OPERATIONAL_MPS)

# Names of the four operational gates, in the order they are reported. They
# are counted per leg so a rerun log can say which gate the label is actually
# made of; on the synthetic corpus the vertical gate never fires and solid
# obstruction rejects more legs than the three wind gates together.
GATE_NAMES = ("obstruction", "crosswind", "tailwind", "vertical", "gust")

# -- wind rose ---------------------------------------------------------------
# UNIFORM is the default: the label is then "fraction of solved inflow sectors
# under which the site is operable", which is a neutral statement about every
# city. Weighting all 11 cities by one city's climatology (the retired
# behaviour) makes the cross-city column's ground truth a Shanghai statement
# about Hong Kong, whose annual rose is E/NE monsoon dominated.
WIND_ROSE_ANGLES = np.arange(0.0, 360.0, 22.5, dtype="float64")  # 16 sectors
UNIFORM_WIND_ROSE = np.full(WIND_ROSE_ANGLES.size, 1.0 / WIND_ROSE_ANGLES.size,
                            dtype="float64")

# Shanghai 16-sector wind rose (Pudong-style, bimodal SE/NW). This is a
# climatology, not a flow field: it only supplies the annual occurrence
# frequency each directional solve is weighted by. Kept as an opt-in
# sensitivity variant (``wind_rose: shanghai``), never as the default.
SHANGHAI_WIND_ROSE = np.array([
    0.045, 0.050, 0.075, 0.095,   #  0, 22.5, 45, 67.5   (N..ENE)
    0.080, 0.070, 0.085, 0.110,   # 90, 112.5, 135, 157.5 (E..SSE)
    0.095, 0.060, 0.045, 0.035,   # 180, 202.5, 225, 247.5 (S..WSW)
    0.040, 0.055, 0.080, 0.080,   # 270, 292.5, 315, 337.5 (W..NNW)
], dtype="float64")
SHANGHAI_WIND_ROSE = SHANGHAI_WIND_ROSE / SHANGHAI_WIND_ROSE.sum()

DEFAULT_WIND_ROSE = "uniform"
WIND_ROSE_TABLES = {
    "uniform": UNIFORM_WIND_ROSE,
    "shanghai": SHANGHAI_WIND_ROSE,
}
WIND_ROSE_SOURCES = {
    "uniform": "uniform 16-sector weights (city-neutral, default)",
    "shanghai": ("Shanghai 16-sector annual climatology "
                 "(sensitivity variant, applied to every city)"),
}


def resolve_wind_rose(cfg: dict | None = None) -> tuple[str, np.ndarray, str]:
    """Return ``(mode, 16-sector weights, human-readable source)``.

    An unknown mode is an error, not a silent fallback to the default: the
    rose changes the label, so a typo must not quietly ship a different
    benchmark under the same schema stamp.
    """
    mode = str((cfg or {}).get("wind_rose", DEFAULT_WIND_ROSE)).lower()
    if mode not in WIND_ROSE_TABLES:
        raise ValueError(
            f"Unknown wind_rose {mode!r}; known: {sorted(WIND_ROSE_TABLES)}")
    return mode, WIND_ROSE_TABLES[mode], WIND_ROSE_SOURCES[mode]


FEATURE_NAMES = ["avail_margin", "gust_intensity", "approach_turb", "climb_energy"]


def label_constants(cfg: dict | None = None) -> dict:
    """The full constant set the label depends on, for the payload stamp."""
    cfg = cfg or {}
    mode, _, source = resolve_wind_rose(cfg)
    return {
        "approach_slope": float(cfg.get("approach_slope", APPROACH_SLOPE)),
        "approach_length_m": float(cfg.get("approach_length_m", APPROACH_LENGTH_M)),
        "n_approach_headings": int(cfg.get("n_approach_headings", N_APPROACH_HEADINGS)),
        "crosswind_limit_mps": float(cfg.get("crosswind_limit_mps", CROSSWIND_LIMIT_MPS)),
        "tailwind_limit_mps": float(cfg.get("tailwind_limit_mps", TAILWIND_LIMIT_MPS)),
        "vertical_limit_mps": float(cfg.get("vertical_limit_mps", VERTICAL_LIMIT_MPS)),
        "gust_limit_mps": float(cfg.get("gust_limit_mps", GUST_LIMIT_MPS)),
        "gust_limit_source": "data.task2_synthetic.SUSTAINED_OPERATIONAL_MPS",
        "gust_proxy": "abs(U_h) + 2*sqrt(2*TKE/3)",
        # The rose is part of the label definition, so it belongs in the stamp
        # a cache is validated against.
        "wind_rose": mode,
        "wind_rose_source": source,
    }


def _builder_git_sha() -> str:
    """Short git sha of the tree that built the cache (best effort)."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"],
                           cwd=str(Path(__file__).resolve().parent),
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


# -- low-level helpers -------------------------------------------------------
def _load_case_fields(nc_path: Path) -> dict:
    """Return u, v, w, tke, fluid plus the grid spacing read FROM THE DATA.

    dx/dy/dz come from the NetCDF coordinate arrays, falling back to the
    ``grid_spacing_m`` attribute. They are never hard-coded: the legacy
    DX_DEFAULT = 20 m constant described the retired 20 m paper grid and
    would halve every horizontal geometry constant on the 40 m v2 corpus
    (T4-05, same fix already applied in data/task3_sensors.py:430).
    """
    import xarray as xr  # local import: the dataset side must import this
                         # module for its provenance stamp without needing
                         # the NetCDF stack installed.
    with xr.open_dataset(nc_path) as ds:
        u = ds["u_avg_u"].values.astype("float32")
        out = {
            "u": u,
            "v": ds["u_avg_v"].values.astype("float32"),
            "w": ds["u_avg_w"].values.astype("float32"),
            "tke": ds["tke"].values.astype("float32") if "tke" in ds
                   else np.zeros_like(u, dtype="float32"),
            "fluid": ds["fluid"].values.astype("float32") if "fluid" in ds
                     else np.ones_like(u, dtype="float32"),
            "wind_angle_deg": float(ds.attrs.get("wind_angle_deg", 0.0)),
            "city": str(ds.attrs.get("city", nc_path.parent.name)),
        }
        attr_spacing = ds.attrs.get("grid_spacing_m", None)
        for axis, key in (("x", "dx"), ("y", "dy"), ("z", "dz")):
            if axis in ds.coords and ds[axis].values.size > 1:
                out[key] = float(np.diff(ds[axis].values).mean())
            elif attr_spacing is not None:
                out[key] = float(attr_spacing)
            else:
                raise KeyError(
                    f"{nc_path} has neither a '{axis}' coordinate nor a "
                    f"grid_spacing_m attribute; refusing to guess the spacing."
                )
    return out


def _stable_seed(*parts: object) -> int:
    """Deterministic 63-bit seed from arbitrary parts.

    Python's built-in ``hash`` is salted per process, so it cannot be used:
    the site set must be identical in the parent and in every worker.
    """
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def _rooftop_mask(fluid: np.ndarray) -> np.ndarray:
    """Boolean (Z, Y, X) mask of fluid cells sitting directly on a solid cell.

    A vertiport pad is a rooftop, not a point in mid-air, so the candidate
    must be the first fluid cell above a building. The legacy sampler
    accepted ANY fluid cell in the 40-120 m slab, which put most candidates
    in free air above the canopy where the flow is uniform and the ranking
    problem degenerate.
    """
    mask = np.zeros(fluid.shape, dtype=bool)
    mask[1:] = (fluid[1:] > 0.5) & (fluid[:-1] <= 0.5)
    return mask


def _sample_rooftop_sites(fluid: np.ndarray, x_m: np.ndarray, y_m: np.ndarray,
                          z_m: np.ndarray, M: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw M rooftop anchors inside the central core slab.

    Returns ``(coords_m (M, 3) float32, site_idx (M, 3) int64 as z, y, x)``.
    """
    Z, Y, X = fluid.shape
    roof = _rooftop_mask(fluid)
    cx = 0.5 * (float(x_m[0]) + float(x_m[-1]))
    cy = 0.5 * (float(y_m[0]) + float(y_m[-1]))
    half = CORE_HALF_KM * 1000.0
    in_x = np.abs(x_m - cx) <= half
    in_y = np.abs(y_m - cy) <= half
    # A cell counts as inside the 40-120 m rooftop band if its own extent
    # overlaps the band. On the 40 m lattice a strict centre test would leave
    # only two candidate layers, which is an artefact of the discretisation
    # rather than a siting rule.
    half_dz = 0.5 * float(z_m[1] - z_m[0]) if z_m.size > 1 else 0.0
    in_z = ((z_m + half_dz) >= ROOFTOP_Z_MIN_M) & ((z_m - half_dz) <= ROOFTOP_Z_MAX_M)
    box = in_z[:, None, None] & in_y[None, :, None] & in_x[None, None, :]
    cand = roof & box
    if int(cand.sum()) < M:
        # Rare on a real city domain; relax the core box before relaxing the
        # rooftop constraint, because the rooftop constraint is the physical
        # one and the core box is only a framing choice.
        cand = roof & in_z[:, None, None]
    if int(cand.sum()) == 0:
        raise RuntimeError("No rooftop cells in the sampling slab.")
    zs, ys, xs = np.where(cand)
    n = zs.size
    replace = n < M
    picks = rng.choice(n, size=M, replace=replace)
    site_idx = np.stack([zs[picks], ys[picks], xs[picks]], axis=1).astype("int64")
    coords = np.stack([x_m[site_idx[:, 2]], y_m[site_idx[:, 1]],
                       z_m[site_idx[:, 0]]], axis=1).astype("float32")
    return coords, site_idx


def _gather(arr: np.ndarray, zg: np.ndarray, yg: np.ndarray,
            xg: np.ndarray) -> np.ndarray:
    Z, Y, X = arr.shape
    return arr[np.clip(zg, 0, Z - 1), np.clip(yg, 0, Y - 1), np.clip(xg, 0, X - 1)]


# -- label -------------------------------------------------------------------
def _leg_flyable(site_idx: np.ndarray, fields: dict, dx: float, dy: float,
                 dz: float, psi_rad: float,
                 cfg: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Is the approach leg on heading ``psi`` flyable, and which gates failed?

    ``psi`` is the aircraft's ground track on final approach, so the corridor
    lies behind the pad along ``-psi`` and rises at the 8:1 slope. Every
    sampled point must clear all four operational gates; a single violated
    sample fails the whole leg (max-of-thresholds over the corridor).

    Returns ``(ok (M,) bool, fails {gate: (M,) bool})``, where ``fails[g]`` is
    True for a leg that gate ``g`` rejected at at least one sampled point.
    A leg can be rejected by several gates at once, so the counters do not sum
    to the infeasible count; ``obstruction`` alone versus a wind gate is the
    distinction the attribution exists to expose.
    """
    slope = float(cfg.get("approach_slope", APPROACH_SLOPE))
    length = float(cfg.get("approach_length_m", APPROACH_LENGTH_M))
    cw_lim = float(cfg.get("crosswind_limit_mps", CROSSWIND_LIMIT_MPS))
    tw_lim = float(cfg.get("tailwind_limit_mps", TAILWIND_LIMIT_MPS))
    vs_lim = float(cfg.get("vertical_limit_mps", VERTICAL_LIMIT_MPS))
    g_lim = float(cfg.get("gust_limit_mps", GUST_LIMIT_MPS))

    u, v, w = fields["u"], fields["v"], fields["w"]
    tke, fluid = fields["tke"], fields["fluid"]
    ex, ey = math.cos(psi_rad), math.sin(psi_rad)

    n_steps = max(1, int(round(length / max(dx, 1e-6))))
    dists = np.linspace(0.0, length, n_steps + 1)

    ok = np.ones(site_idx.shape[0], dtype=bool)
    fails = {g: np.zeros(site_idx.shape[0], dtype=bool) for g in GATE_NAMES}
    # No early exit once every leg has failed: the corridor is at most a
    # handful of samples long, and stopping early would truncate the gate
    # attribution counters into an artefact of the marching order.
    for d in dists:
        xg = np.rint(site_idx[:, 2] - (d * ex) / dx).astype("int64")
        yg = np.rint(site_idx[:, 1] - (d * ey) / dy).astype("int64")
        zg = np.rint(site_idx[:, 0] + (d / slope) / dz).astype("int64")
        uu = _gather(u, zg, yg, xg).astype("float64")
        vv = _gather(v, zg, yg, xg).astype("float64")
        ww = _gather(w, zg, yg, xg).astype("float64")
        kk = _gather(tke, zg, yg, xg).astype("float64")
        solid = _gather(fluid, zg, yg, xg) <= 0.5
        along = uu * ex + vv * ey              # > 0 pushes the aircraft along
        cross = np.abs(uu * ey - vv * ex)
        speed = np.hypot(uu, vv)
        gust = speed + 2.0 * np.sqrt(np.maximum(2.0 / 3.0 * kk, 0.0))
        bad = {
            "obstruction": solid,              # corridor must clear the geometry
            "crosswind": cross > cw_lim,
            "tailwind": np.maximum(along, 0.0) > tw_lim,
            "vertical": np.abs(ww) > vs_lim,
            "gust": gust > g_lim,
        }
        for g, m in bad.items():
            fails[g] |= m
            ok &= ~m
    return ok, fails


def _empty_attribution() -> dict:
    out = {"n_legs": 0, "n_legs_infeasible": 0,
           "n_legs_obstruction_only": 0, "n_legs_wind_only": 0}
    out.update({f"n_fail_{g}": 0 for g in GATE_NAMES})
    return out


def _accumulate_attribution(acc: dict, ok: np.ndarray,
                            fails: dict[str, np.ndarray]) -> None:
    infeasible = ~ok
    acc["n_legs"] += int(ok.size)
    acc["n_legs_infeasible"] += int(infeasible.sum())
    wind = np.zeros_like(ok)
    for g in GATE_NAMES:
        acc[f"n_fail_{g}"] += int(fails[g].sum())
        if g != "obstruction":
            wind |= fails[g]
    acc["n_legs_obstruction_only"] += int((fails["obstruction"] & ~wind).sum())
    acc["n_legs_wind_only"] += int((wind & ~fails["obstruction"]).sum())


def _finalise_attribution(acc: dict) -> dict:
    """Add the fractions the paper wording depends on."""
    n_bad = max(int(acc["n_legs_infeasible"]), 1)
    out = dict(acc)
    for g in GATE_NAMES:
        out[f"frac_fail_{g}"] = float(acc[f"n_fail_{g}"]) / n_bad
    out["frac_obstruction_only"] = float(acc["n_legs_obstruction_only"]) / n_bad
    out["frac_wind_only"] = float(acc["n_legs_wind_only"]) / n_bad
    out["frac_infeasible"] = (float(acc["n_legs_infeasible"])
                              / max(int(acc["n_legs"]), 1))
    # A single number for the rerun log: if this is above ~0.9 the label is
    # essentially a geometric obstruction test and the paper must say so
    # rather than claim four binding operational gates.
    out["obstruction_dominance"] = out["frac_obstruction_only"]
    return out


def _direction_operable(site_idx: np.ndarray, fields: dict, dx: float,
                        dy: float, dz: float, cfg: dict,
                        attribution: dict | None = None) -> np.ndarray:
    """Boolean (M,): operable under this solve if ANY heading is flyable."""
    n_head = int(cfg.get("n_approach_headings", N_APPROACH_HEADINGS))
    out = np.zeros(site_idx.shape[0], dtype=bool)
    for h in range(n_head):
        psi = 2.0 * math.pi * h / n_head
        ok, fails = _leg_flyable(site_idx, fields, dx, dy, dz, psi, cfg)
        if attribution is not None:
            _accumulate_attribution(attribution, ok, fails)
        out |= ok
    return out


def _procedure_availability(site_idx: np.ndarray, fields_by_angle: dict,
                            dx: float, dy: float, dz: float,
                            cfg: dict) -> tuple[np.ndarray, np.ndarray,
                                                list[float], str, dict]:
    """Wind-rose-weighted operational availability in [0, 1].

    ``fields_by_angle`` maps inflow angle (deg) to a loaded field dict. The
    rose weights come from the resolved 16-sector table (uniform by default)
    and are renormalised over the angles actually present, so a slot that is
    missing a solve is still a valid (documented) query rather than a silent
    15/16 label.

    Also returns the rose mode and the per-gate attribution counters over
    every (site, heading, direction) leg the label was built from.
    """
    mode, table, _ = resolve_wind_rose(cfg)
    angles = sorted(fields_by_angle)
    weights = []
    for a in angles:
        k = int(round((a % 360.0) / 22.5)) % len(table)
        weights.append(float(table[k]))
    wsum = float(sum(weights)) or 1.0
    weights = [w / wsum for w in weights]

    attribution = _empty_attribution()
    operable = np.zeros((site_idx.shape[0], len(angles)), dtype=bool)
    for j, a in enumerate(angles):
        operable[:, j] = _direction_operable(site_idx, fields_by_angle[a],
                                             dx, dy, dz, cfg,
                                             attribution=attribution)
    avail = (operable.astype("float64") * np.asarray(weights)[None, :]).sum(axis=1)
    return (avail.astype("float32"), operable, weights, mode,
            _finalise_attribution(attribution))


# -- features ----------------------------------------------------------------
def _site_features(site_idx: np.ndarray, fields: dict, dx: float, dy: float,
                   dz: float, cfg: dict) -> np.ndarray:
    """(M, 4) per-site features from the OBSERVED direction's solve only.

    The label aggregates all 16 solves; a model sees one. That information
    gap, together with the corridor gate, is what the task measures.
    """
    u_avail = float(cfg.get("u_avail_mps", U_AVAIL_MPS))
    gust_thr = float(cfg.get("gust_threshold_mps", GUST_THRESHOLD_MPS))
    r_app = float(cfg.get("approach_radius_m", APPROACH_RADIUS_M))
    h_app = float(cfg.get("approach_height_m", APPROACH_HEIGHT_M))
    h_climb = float(cfg.get("climb_height_m", CLIMB_HEIGHT_M))

    u, v, w, k = fields["u"], fields["v"], fields["w"], fields["tke"]
    horiz = np.sqrt(u ** 2 + v ** 2)
    sigma_u = np.sqrt(np.clip(2.0 / 3.0 * k, 0.0, None))
    Z, Y, X = horiz.shape

    r_cells = max(1, int(round(r_app / max(dx, 1e-6))))
    h_cells = max(1, int(round(h_app / max(dz, 1e-6))))
    climb_cells = max(1, int(round(h_climb / max(dz, 1e-6))))

    M = site_idx.shape[0]
    feats = np.zeros((M, 4), dtype="float32")
    zg_all, yg_all, xg_all = site_idx[:, 0], site_idx[:, 1], site_idx[:, 2]

    uh = _gather(horiz, zg_all, yg_all, xg_all)
    feats[:, 0] = np.clip((u_avail - uh) / max(u_avail, 1e-3), 0.0, 1.0)
    sg = _gather(sigma_u, zg_all, yg_all, xg_all)
    feats[:, 1] = np.minimum(sg / max(gust_thr, 1e-3), 1.5)

    for m in range(M):
        zg, yg, xg = int(zg_all[m]), int(yg_all[m]), int(xg_all[m])
        z1 = min(Z, zg + h_cells + 1)
        y0 = max(0, yg - r_cells); y1 = min(Y, yg + r_cells + 1)
        x0 = max(0, xg - r_cells); x1 = min(X, xg + r_cells + 1)
        box = k[zg:z1, y0:y1, x0:x1]
        feats[m, 2] = float(box.mean()) if box.size else 0.0
        z1c = min(Z, zg + climb_cells + 1)
        col_h = horiz[zg:z1c, yg, xg]
        col_w = w[zg:z1c, yg, xg]
        climb = 0.5 * float((col_h ** 2).mean()) + float(np.mean(np.abs(col_w))) ** 2
        feats[m, 3] = float(climb)
    return feats


def _add_sensor_noise(clean: np.ndarray, noise_std: float,
                      rng: np.random.Generator) -> np.ndarray:
    """20 percent Gaussian sensor noise on the model-visible features.

    Called strictly AFTER the label has been computed, and the label never
    reads this array (T4-04: in the retired pipeline the noise was inside
    both the label and the input, so it protected nothing).
    """
    scale = np.maximum(np.std(clean, axis=0, keepdims=True), 1e-3)
    noise = rng.normal(0.0, noise_std * scale, clean.shape)
    return (clean + noise).astype("float32")


# -- index grouping ----------------------------------------------------------
def group_index_by_slot(index: dict) -> dict[tuple[str, str], list[dict]]:
    """Group index entries by ``(city, slot)`` keeping wind_direction order."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for entry in index["cases"]:
        key = (str(entry.get("city", "")), str(entry.get("slot", "")))
        groups.setdefault(key, []).append(entry)
    for key in groups:
        groups[key].sort(key=lambda e: float(e.get("wind_direction", 0.0)))
    return groups


# -- public API --------------------------------------------------------------
def build_for_slot(entries: Sequence[dict], out_root: Path,
                   n_sites: int = DEFAULT_M_SITES,
                   seed: int = 0,
                   cfg_overrides: dict | None = None,
                   index_path: str = "",
                   verbose: bool = True) -> list[dict]:
    """Build all sibling queries of one ``(city, slot)`` from the real solves.

    Returns one manifest record per entry (i.e. per index case / per query).
    """
    cfg = dict(cfg_overrides or {})
    if not entries:
        return []
    city = str(entries[0].get("city", ""))
    slot = str(entries[0].get("slot", ""))

    fields_by_angle: dict[float, dict] = {}
    spacings: list[tuple[float, float, float]] = []
    shapes: set[tuple[int, int, int]] = set()
    for e in entries:
        f = _load_case_fields(Path(e["path"]))
        ang = float(e.get("wind_direction", f["wind_angle_deg"]))
        if ang in fields_by_angle:
            # Two cases claiming the same sector would silently drop one solve
            # from the rose and leave the label short of its stated coverage.
            raise RuntimeError(
                f"[task4-sites] slot {city}/{slot} has two cases at "
                f"wind_direction={ang}; check the index."
            )
        fields_by_angle[ang] = f
        spacings.append((f["dx"], f["dy"], f["dz"]))
        shapes.add(tuple(int(s) for s in f["u"].shape))
    if len(shapes) != 1:
        raise RuntimeError(
            f"[task4-sites] slot {city}/{slot} mixes lattices {sorted(shapes)}; "
            f"site indices would not be comparable across its directions."
        )
    # The Shanghai corpus spans two nearly identical lattices (39.65 m vs
    # 40.10 m). Within a slot the array shape is identical, so we use the
    # median spacing and record the spread rather than refusing to build.
    dx = float(np.median([s[0] for s in spacings]))
    dy = float(np.median([s[1] for s in spacings]))
    dz = float(np.median([s[2] for s in spacings]))
    spacing_spread = float(max(s[0] for s in spacings) - min(s[0] for s in spacings))

    # One site set per (city, slot): seeded from the slot identity so all 16
    # sibling directions see the same rooftops, and so the set is stable
    # across processes and reruns.
    site_rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), _stable_seed(city, slot)]))
    ref = fields_by_angle[sorted(fields_by_angle)[0]]
    Z, Y, X = ref["u"].shape
    x_m = (np.arange(X) + 0.5) * dx
    y_m = (np.arange(Y) + 0.5) * dy
    z_m = (np.arange(Z) + 0.5) * dz
    coords, site_idx = _sample_rooftop_sites(ref["fluid"], x_m, y_m, z_m,
                                             n_sites, site_rng)

    avail, operable, rose_w, rose_mode, attribution = _procedure_availability(
        site_idx, fields_by_angle, dx, dy, dz, cfg)
    angles = sorted(fields_by_angle)
    if verbose:
        print(f"[task4-sites] {city}/{slot}: {len(angles)} solves, "
              f"dx={dx:.3f} dz={dz:.3f}, rose={rose_mode}, availability "
              f"mean={avail.mean():.3f} std={avail.std():.3f} "
              f"unique={len(np.unique(avail))}", flush=True)
        print(f"[task4-sites] {city}/{slot}: gates over "
              f"{attribution['n_legs']} legs, "
              f"{attribution['n_legs_infeasible']} infeasible; "
              + ", ".join(f"{g}={attribution['n_fail_' + g]}"
                          for g in GATE_NAMES)
              + f"; obstruction-only={attribution['frac_obstruction_only']:.3f}, "
                f"wind-only={attribution['frac_wind_only']:.3f}", flush=True)

    noise_std = float(cfg.get("feature_noise_std", FEATURE_NOISE_STD))
    consts = label_constants(cfg)
    sha = _builder_git_sha()
    results: list[dict] = []
    for e in entries:
        ang = float(e.get("wind_direction", 0.0))
        f = fields_by_angle[ang]
        clean = _site_features(site_idx, f, dx, dy, dz, cfg)
        # Independent noise draw per query: the 16 siblings are 16 separate
        # observations of the same rooftops, not one observation re-used.
        noise_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), _stable_seed(city, slot, ang)]))
        noisy = _add_sensor_noise(clean, noise_std, noise_rng)
        case_id = str(e.get("case_id", Path(e["path"]).stem))
        out_path = out_root / city / f"{case_id}.pt"
        payload = {
            "coords": torch.from_numpy(coords),
            "site_idx": torch.from_numpy(site_idx),
            "features": torch.from_numpy(noisy),
            "features_clean": torch.from_numpy(clean),
            "gt_score": torch.from_numpy(avail.copy()),
            "availability": torch.from_numpy(avail.copy()),
            "operable": torch.from_numpy(operable),
            "city": city,
            "slot": slot,
            "wind_direction": ang,
            "case_id": case_id,
            "seed": int(seed),
            "meta": {
                "label_fn": LABEL_FN_NAME,
                "label_schema_version": LABEL_SCHEMA_VERSION,
                "label_constants": consts,
                "builder_git_sha": sha,
                "index_path": str(index_path),
                "n_sites": int(n_sites),
                "dx": dx, "dy": dy, "dz": dz,
                "dx_spread_m": spacing_spread,
                "wind_rose_angles_deg": [float(a) for a in angles],
                "wind_rose": [float(w) for w in rose_w],
                # Which rose weighted the label. Uniform is the default and
                # is city-neutral; 'shanghai' weights every city (Hong Kong
                # included) by one climatology and is a sensitivity variant
                # the paper must name if it is used.
                "wind_rose_mode": rose_mode,
                "wind_rose_source": WIND_ROSE_SOURCES[rose_mode],
                # Per-gate leg counters: which gate the label is made of.
                "gate_attribution": attribution,
                "n_directions": int(len(angles)),
                "feature_noise_std": noise_std,
                "u_avail_mps": float(cfg.get("u_avail_mps", U_AVAIL_MPS)),
                "gust_threshold_mps": float(cfg.get("gust_threshold_mps",
                                                    GUST_THRESHOLD_MPS)),
                "approach_radius_m": float(cfg.get("approach_radius_m",
                                                   APPROACH_RADIUS_M)),
                "approach_height_m": float(cfg.get("approach_height_m",
                                                   APPROACH_HEIGHT_M)),
                "climb_height_m": float(cfg.get("climb_height_m", CLIMB_HEIGHT_M)),
                "feature_names": list(FEATURE_NAMES),
            },
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)
        results.append({
            "case_id": case_id,
            "city": city,
            "slot": slot,
            "wind_direction": ang,
            "n_sites": int(n_sites),
            "out": str(out_path),
            "nc_path": str(e["path"]),
            "label_mean": float(avail.mean()),
            "label_std": float(avail.std()),
            "label_n_unique": int(len(np.unique(avail))),
            "wind_rose_mode": rose_mode,
            "gate_attribution": attribution,
        })
    return results


def _one_slot(args):
    key, entries, out_root, n_sites, seed, cfg_overrides, index_path = args
    return key, build_for_slot(entries, out_root, n_sites=n_sites, seed=seed,
                               cfg_overrides=cfg_overrides,
                               index_path=index_path)


def build_from_index(index_path: Path, out_root: Path,
                     n_sites: int = DEFAULT_M_SITES,
                     seed: int = 0,
                     workers: int = 1,
                     cfg_overrides: dict | None = None) -> list[dict]:
    """Build every ``(city, slot)`` group in ``index_path``.

    Work is grouped per slot because the label needs all 16 sibling solves at
    once. Each slot loads 16 volumes at roughly 29 s per case measured
    serially, so a 287-case index is about 2.3 h serial and 25 min at 6
    workers; the per-(site, direction) operability tensor is 200 x 16
    booleans and is computed once per slot for all its queries.
    """
    with index_path.open() as f:
        idx = json.load(f)
    groups = group_index_by_slot(idx)
    jobs = [(key, entries, out_root, n_sites, seed, cfg_overrides, str(index_path))
            for key, entries in sorted(groups.items())]

    n_short = [(k, len(v)) for k, v in sorted(groups.items())
               if len(v) != len(WIND_ROSE_ANGLES)]
    if n_short:
        print(f"[task4-sites] {len(n_short)} slot(s) do not have all 16 solves "
              f"{n_short}; their rose weights are renormalised over the "
              f"available sectors and n_directions is recorded per payload.",
              flush=True)

    per_key: dict[tuple[str, str], list[dict]] = {}
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one_slot, a) for a in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                key, recs = fut.result()
                per_key[key] = recs
                print(f"[task4-sites] slot {i}/{len(futs)}", flush=True)
    else:
        for i, a in enumerate(jobs, 1):
            key, recs = _one_slot(a)
            per_key[key] = recs
            print(f"[task4-sites] slot {i}/{len(jobs)}", flush=True)

    results: list[dict] = []
    for key in sorted(per_key):
        results.extend(per_key[key])

    rose_mode, rose_table, rose_source = resolve_wind_rose(cfg_overrides or {})
    corpus_attr = _empty_attribution()
    seen_slots: set[tuple[str, str]] = set()
    for rec in results:
        key = (rec["city"], rec["slot"])
        if key in seen_slots:
            continue          # the counters are per slot, shared by its 16 queries
        seen_slots.add(key)
        for k in corpus_attr:
            corpus_attr[k] += int(rec.get("gate_attribution", {}).get(k, 0))
    corpus_attr = _finalise_attribution(corpus_attr)
    print(f"[task4-sites] corpus gate attribution over {corpus_attr['n_legs']} "
          f"legs: obstruction-only={corpus_attr['frac_obstruction_only']:.3f}, "
          f"wind-only={corpus_attr['frac_wind_only']:.3f}, "
          + ", ".join(f"{g}={corpus_attr['frac_fail_' + g]:.3f}"
                      for g in GATE_NAMES), flush=True)

    manifest = out_root / MANIFEST_NAME
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "cases": results,
        "n_sites": n_sites,
        "seed": seed,
        "label_fn": LABEL_FN_NAME,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "label_constants": label_constants(cfg_overrides or {}),
        "builder_git_sha": _builder_git_sha(),
        "index_path": str(index_path),
        "feature_names": list(FEATURE_NAMES),
        "wind_rose_mode": rose_mode,
        "wind_rose_reference": rose_table.tolist(),
        "wind_rose_angles_deg": WIND_ROSE_ANGLES.tolist(),
        "wind_rose_source": rose_source,
        "gate_attribution": corpus_attr,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-sites", type=int, default=DEFAULT_M_SITES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--wind-rose", default=DEFAULT_WIND_ROSE,
                    choices=sorted(WIND_ROSE_TABLES),
                    help="label weighting over the 16 inflow sectors; "
                         "'uniform' is city-neutral and is the default, "
                         "'shanghai' is the climatology sensitivity variant")
    a = ap.parse_args()
    # No --dx / --dz: the spacing is read from each NetCDF's coordinates.
    res = build_from_index(a.index, a.out, a.n_sites, a.seed, a.workers,
                           cfg_overrides={"wind_rose": a.wind_rose})
    print(json.dumps({"cases_written": len(res)}, indent=2))
