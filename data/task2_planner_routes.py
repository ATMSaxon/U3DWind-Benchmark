"""Task 2 planner route generator and point-mass quadrotor energy model.

For each LAAT Shanghai direction case, sample ``n_per_case`` random
(start, end) waypoint pairs within the fluid (non-solid) portion of the
3D wind field, satisfying:

    - Euclidean distance in [1 km, 5 km]
    - altitude (z) in [60 m, 200 m]
    - both endpoints in fluid cells (i.e. not inside the `solid_mask` if present)

The per-case ``.pt`` payload stores the raw wind field, a voxel-level
solid/obstacle mask, cell sizes (dx, dz), and the list of (p_s, p_e)
pairs. Each baseline planner consumes this payload and produces a
trajectory ``r*(t)`` that the shared energy evaluator scores.

Energy model
------------
The point-mass quadrotor electrical-energy model used by both
trajectory-generation tooling and the evaluator is a *power* model
integrated over the segment flight time, so that every term carries
watts and the segment total carries joules:

    E_seg = (P_hover + P_drag) * dt                                  [J]

    P_hover = alpha * (m g)^{3/2} / sqrt(2 rho A_disk)               [W]
    P_drag  = alpha * beta * ||u_rel||^3,  beta = 0.5 rho C_D A_ref  [W]

where
    ``dt = ||dr|| / V_ref``       segment flight time [s]
    ``u_rel = wind - v_vehicle``  vehicle-relative wind [m/s]
    ``alpha = 1 / (eta_motor * eta_prop)`` electrical-overhead factor

``P_hover`` is momentum theory for a hovering rotor (induced power
T * sqrt(T / (2 rho A)) with T = m g), and ``P_drag`` is the classical
drag-power scaling P = F_D . v_air = (0.5 rho C_D A ||u_rel||^2) ||u_rel||,
i.e. cubic in the airspeed. The cubic term is what makes a head-wind leg
materially more expensive than the same leg flown down-wind: at the
reference constants below the drag term is roughly half of the hover term
in still air and swings by tens of percent for a few m/s of head or tail
wind, which is the whole point of a wind-aware planner benchmark.

Calibration reference (recomputed and confirmed by review; pinned in
tests/test_task2_planner_energy.py so a constant edit cannot move them
silently). At V_ref = 15 m/s cruise, still air:

    P_hover = 119.8 W, P_drag = 106.4 W, P_total = 226.2 W
    1 km leg: dt = 66.7 s, E = 15.08 kJ

and against that still-air leg the wind term moves the total by

    head wind  5 / 8 / 10 m/s: +64 / +123 / +171 percent
    tail wind  5 / 8 / 10 m/s: -33 /  -42 /  -45 percent

These are large, and deliberately so: they follow from the cubic law once
the airspeed is |V_ref +/- u|, and the failure mode being fixed was the
retired force-squared model in which the wind moved the total by 0.2
percent, i.e. a wind-blind planner scored the same as a wind-aware one.
The asymmetry is physical (a head wind raises the airspeed above cruise,
a tail wind can only lower it to zero). If a future revision wants the
wind term merely sensitive rather than dominant, retune DRAG_AREA_M2
(and re-derive the numbers above) rather than reshaping the power law.

The previous revision of this file summed ``||T||^2`` (newtons squared)
and ``beta ||u_rel||^2`` (newtons) inside one bracket. That is
dimensionally inconsistent, and because (m g)^2 = 216 N^2 dwarfed the
drag contribution the wind moved the reported energy by about 0.2
percent, i.e. the benchmark could not distinguish a wind-aware planner
from a geometric one.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xarray as xr


# --- physical constants for the point-mass quadrotor ------------------------
GRAVITY_MPS2 = 9.81
MASS_KG = 1.5                       # a 1.5 kg quadrotor (package delivery class)
REF_VELOCITY = 15.0                 # cruise airspeed [m/s]
AIR_DENSITY_KGM3 = 1.225            # sea-level ISA density [kg/m^3]
ROTOR_DISK_AREA_M2 = 0.196          # 4 rotors x 0.125 m radius [m^2]
DRAG_AREA_M2 = 0.035                # C_D * A_ref of the airframe [m^2]
ENERGY_ALPHA = 1.0 / (0.85 * 0.80)  # ~1.47; electrical efficiency factor
# beta = 0.5 * rho * C_D * A_ref [kg/m]: the drag-power coefficient, so that
# P_drag = alpha * beta * ||u_rel||^3 watts (drag force times airspeed).
ENERGY_BETA = 0.5 * AIR_DENSITY_KGM3 * DRAG_AREA_M2
DX_DEFAULT = 20.0                   # horizontal cell size [m]
DZ_DEFAULT = 40.0                   # vertical cell size [m]
DEFAULT_N_PER_CASE = 50
DEFAULT_MIN_DIST = 1_000.0          # 1 km
DEFAULT_MAX_DIST = 5_000.0          # 5 km
DEFAULT_ALT_MIN = 60.0
DEFAULT_ALT_MAX = 200.0

# --- manifest identity ------------------------------------------------------
# The planner route cache used to be written as cache/task4/task4_manifest.json,
# from the days when trajectory planning was Task 4. After the renumbering that
# name belongs to the site-ranking track, so the planner cache gets its own
# directory and file name and every manifest carries a provenance stamp.
PLANNER_MANIFEST_NAME = "task2_planner_manifest.json"
PLANNER_MANIFEST_KIND = "task2_planner_routes"
PROVENANCE_KEY = "provenance"


def build_solid_mask(field: np.ndarray, tke: np.ndarray | None = None) -> np.ndarray:
    """Heuristic solid/obstacle voxel mask (Z, Y, X) as bool.

    A cell is marked solid if all three velocity components are ~zero and
    turbulent kinetic energy is also ~zero - the typical LAAT CFD signature
    for cells cut by the building geometry.
    """
    u_mag = np.linalg.norm(field[:3], axis=0)
    solid = u_mag < 1e-4
    if tke is not None:
        solid &= tke < 1e-4
    return solid.astype(np.bool_)


def _trilinear(field: np.ndarray, zg: float, yg: float, xg: float) -> np.ndarray:
    C, Z, Y, X = field.shape
    zg = float(np.clip(zg, 0.0, Z - 1 - 1e-6))
    yg = float(np.clip(yg, 0.0, Y - 1 - 1e-6))
    xg = float(np.clip(xg, 0.0, X - 1 - 1e-6))
    z0, y0, x0 = int(zg), int(yg), int(xg)
    dz, dy, dx = zg - z0, yg - y0, xg - x0
    c00 = field[:, z0, y0, x0]     * (1 - dx) + field[:, z0, y0, x0 + 1] * dx
    c01 = field[:, z0, y0 + 1, x0] * (1 - dx) + field[:, z0, y0 + 1, x0 + 1] * dx
    c10 = field[:, z0 + 1, y0, x0] * (1 - dx) + field[:, z0 + 1, y0, x0 + 1] * dx
    c11 = field[:, z0 + 1, y0 + 1, x0] * (1 - dx) + field[:, z0 + 1, y0 + 1, x0 + 1] * dx
    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy
    return c0 * (1 - dz) + c1 * dz


def sample_wind(field: np.ndarray, pos_m: np.ndarray,
                dx: float, dz: float) -> np.ndarray:
    """Interpolate wind (u,v,w) at a metric position."""
    xg = pos_m[0] / dx; yg = pos_m[1] / dx; zg = pos_m[2] / dz
    return _trilinear(field[:3], zg, yg, xg).astype(np.float32)


def _in_fluid(solid_mask: np.ndarray, pos_m: np.ndarray,
              dx: float, dz: float) -> bool:
    Z, Y, X = solid_mask.shape
    xi = int(pos_m[0] / dx); yi = int(pos_m[1] / dx); zi = int(pos_m[2] / dz)
    if not (0 <= xi < X and 0 <= yi < Y and 0 <= zi < Z):
        return False
    return not bool(solid_mask[zi, yi, xi])


def _sample_pair(rng: np.random.Generator, domain_m: tuple[float, float, float],
                 solid_mask: np.ndarray, dx: float, dz: float,
                 min_dist: float, max_dist: float,
                 alt_min: float, alt_max: float,
                 max_tries: int = 400) -> tuple[np.ndarray, np.ndarray] | None:
    Lx, Ly, Lz = domain_m
    alt_max_eff = min(alt_max, Lz - 1e-3)
    for _ in range(max_tries):
        ps = np.array([rng.uniform(0.02 * Lx, 0.98 * Lx),
                       rng.uniform(0.02 * Ly, 0.98 * Ly),
                       rng.uniform(alt_min, alt_max_eff)], dtype=np.float32)
        pe = np.array([rng.uniform(0.02 * Lx, 0.98 * Lx),
                       rng.uniform(0.02 * Ly, 0.98 * Ly),
                       rng.uniform(alt_min, alt_max_eff)], dtype=np.float32)
        d = float(np.linalg.norm(pe - ps))
        if not (min_dist <= d <= max_dist):
            continue
        if not _in_fluid(solid_mask, ps, dx, dz):
            continue
        if not _in_fluid(solid_mask, pe, dx, dz):
            continue
        return ps, pe
    return None


def hover_power_w(mass: float = MASS_KG, alpha: float = ENERGY_ALPHA) -> float:
    """Electrical hover power [W] from momentum theory.

    P_induced = T * sqrt(T / (2 rho A_disk)) with T = m g; divided by the
    motor/propeller efficiency product (alpha). At the reference constants
    this is ~120 W for the 1.5 kg airframe, which is the right order for a
    package-delivery quadrotor and keeps the wind-dependent drag term from
    being drowned out.
    """
    thrust_n = mass * GRAVITY_MPS2
    return float(alpha * thrust_n ** 1.5
                 / math.sqrt(2.0 * AIR_DENSITY_KGM3 * ROTOR_DISK_AREA_M2))


def segment_energy(p0: np.ndarray, p1: np.ndarray,
                   wind0: np.ndarray, wind1: np.ndarray,
                   v_ref: float = REF_VELOCITY,
                   alpha: float = ENERGY_ALPHA,
                   beta: float = ENERGY_BETA,
                   mass: float = MASS_KG) -> float:
    """Electrical energy [J] for one (p0 -> p1) segment of the trajectory.

    E = (P_hover + P_drag) * dt with P_drag = alpha * beta * ||u_rel||^3,
    the standard drag-power scaling (drag force times airspeed). Used
    uniformly by the route generator, the evaluator and every planner so
    that all baselines optimise and report in consistent units.
    """
    dr = p1 - p0
    dist = float(np.linalg.norm(dr))
    if dist < 1e-9:
        return 0.0
    dt = dist / max(v_ref, 1e-3)
    direction = dr / dist
    v_vehicle = direction * v_ref
    mean_wind = 0.5 * (np.asarray(wind0) + np.asarray(wind1))
    u_rel = mean_wind - v_vehicle
    speed_rel = float(np.sqrt(np.dot(u_rel, u_rel)))
    p_hover = hover_power_w(mass=mass, alpha=alpha)
    p_drag = alpha * beta * speed_rel ** 3
    return float((p_hover + p_drag) * dt)


def trajectory_energy(traj: np.ndarray, winds: np.ndarray,
                      v_ref: float = REF_VELOCITY,
                      alpha: float = ENERGY_ALPHA,
                      beta: float = ENERGY_BETA,
                      mass: float = MASS_KG) -> float:
    """Sum of segment energies along a (K, 3) trajectory with pre-sampled winds (K, 3)."""
    if traj.shape[0] < 2:
        return 0.0
    total = 0.0
    for k in range(traj.shape[0] - 1):
        total += segment_energy(traj[k], traj[k + 1], winds[k], winds[k + 1],
                                v_ref=v_ref, alpha=alpha, beta=beta, mass=mass)
    return float(total)


def generate_for_case(nc_path: Path, out_path: Path,
                      n_per_case: int = DEFAULT_N_PER_CASE, seed: int = 0,
                      dx: float = DX_DEFAULT, dz: float = DZ_DEFAULT,
                      min_dist: float = DEFAULT_MIN_DIST,
                      max_dist: float = DEFAULT_MAX_DIST,
                      alt_min: float = DEFAULT_ALT_MIN,
                      alt_max: float = DEFAULT_ALT_MAX) -> dict:
    rng = np.random.default_rng(seed)
    with xr.open_dataset(nc_path) as ds:
        u = ds["u_avg_u"].values.astype("float32")
        v = ds["u_avg_v"].values.astype("float32")
        w = ds["u_avg_w"].values.astype("float32")
        tke = ds["tke"].values.astype("float32") if "tke" in ds else None
        city = str(ds.attrs.get("city", nc_path.parent.name))
    field = np.stack([u, v, w], axis=0)       # (3, Z, Y, X)
    solid = build_solid_mask(field, tke)      # (Z, Y, X)
    Z, Y, X = field.shape[1:]
    domain_m = (X * dx, Y * dx, Z * dz)

    starts = np.zeros((n_per_case, 3), dtype=np.float32)
    ends = np.zeros((n_per_case, 3), dtype=np.float32)
    accepted = 0
    for _ in range(n_per_case * 5):
        if accepted >= n_per_case:
            break
        p = _sample_pair(rng, domain_m, solid, dx, dz,
                         min_dist, max_dist, alt_min, alt_max)
        if p is None:
            continue
        starts[accepted] = p[0]; ends[accepted] = p[1]
        accepted += 1
    if accepted < n_per_case:
        starts = starts[:accepted]; ends = ends[:accepted]

    payload = {
        "starts": torch.from_numpy(starts),
        "ends": torch.from_numpy(ends),
        "field": torch.from_numpy(field),               # (3, Z, Y, X)
        "solid_mask": torch.from_numpy(solid),          # (Z, Y, X)
        "dx": float(dx), "dz": float(dz),
        "domain_m": tuple(float(x) for x in domain_m),
        "city": city,
        "case_id": nc_path.stem,
        "nc_path": str(nc_path),
        "physics": {"alpha": ENERGY_ALPHA, "beta": ENERGY_BETA,
                    "mass_kg": MASS_KG, "v_ref": REF_VELOCITY,
                    "gravity": GRAVITY_MPS2},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return {"case_id": nc_path.stem, "city": city,
            "n_pairs": int(accepted), "out": str(out_path)}


def generate_from_index(index_path: Path, out_root: Path,
                        n_per_case: int = DEFAULT_N_PER_CASE, seed: int = 0,
                        dx: float = DX_DEFAULT, dz: float = DZ_DEFAULT) -> list[dict]:
    with index_path.open() as f:
        idx = json.load(f)
    results = []
    for j, entry in enumerate(idx["cases"]):
        case_seed = seed * 10_000 + j
        stem = entry.get("case_id", Path(entry["path"]).stem)
        out_path = out_root / entry["city"] / f"{stem}.pt"
        info = generate_for_case(Path(entry["path"]), out_path,
                                 n_per_case=n_per_case, seed=case_seed,
                                 dx=dx, dz=dz)
        info["nc_path"] = entry["path"]
        # Carry the physical case descriptors through so the IE split can hold
        # out inflow directions exactly like data/splits.py, instead of
        # selecting the test set on wind magnitude (which is the quantity the
        # energy metric is made of).
        for k in ("wind_direction", "wind_speed", "scenario", "slot"):
            if k in entry:
                info[k] = entry[k]
        results.append(info)
    manifest = out_root / PLANNER_MANIFEST_NAME
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "cases": results,
        "n_per_case": n_per_case,
        "seed": seed, "dx": dx, "dz": dz,
        # Provenance stamp: the loader refuses manifests without it so that a
        # config left pointing at the retired cache/task4 route tree (or at a
        # Task 4 site-ranking manifest, which now also lives under a
        # task4_*.json name) fails loudly instead of silently scoring the
        # wrong corpus.
        PROVENANCE_KEY: {
            "kind": PLANNER_MANIFEST_KIND,
            "generator": "data/task2_planner_routes.py",
            "index_path": str(index_path),
            "n_cases": len(results),
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(
                timespec="seconds"),
        },
    }, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=("Build the Task 2 planner route cache. Example:\n"
                     "  python -m data.task2_planner_routes "
                     "--index D:/zhoushixiong/laat_benchmarks/cache/shanghai_index.json "
                     "--out D:/zhoushixiong/laat_benchmarks/cache/task2_planners"),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True,
                    help="Case index carrying city / path / wind_direction")
    ap.add_argument("--out", type=Path, required=True,
                    help=f"Route cache root; the manifest is written to "
                         f"<out>/{PLANNER_MANIFEST_NAME}")
    ap.add_argument("--n-per-case", type=int, default=DEFAULT_N_PER_CASE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dx", type=float, default=DX_DEFAULT)
    ap.add_argument("--dz", type=float, default=DZ_DEFAULT)
    a = ap.parse_args()
    res = generate_from_index(a.index, a.out, a.n_per_case, a.seed, a.dx, a.dz)
    print(json.dumps({"cases_written": len(res)}, indent=2))
