"""Shared trajectory evaluator for the Task 2 planner track (supplementary,
per locked decision G15): energy-optimal UAM routing through a resolved
urban wind field.

Every baseline invokes:

    res = evaluate_trajectory(traj, field, solid_mask, dx, dz,
                              v_ref=..., reference_energy=...)

and receives a dict with::

    total_energy            float, J
    length                  float, m
    min_clearance           float, m (distance to nearest solid cell)
    time_to_reach           float, s (from v_ref and total length)
    robust_success_rate     float in [0,1] under Gaussian gust perturbations
                            (feasibility AND energy budget re-checked on the
                            gust-displaced trajectory, so it can and does
                            differ from the nominal feasibility rate). The
                            trajectory is resampled to a fixed 50 m waypoint
                            spacing first, so the score depends on route
                            geometry and not on the planner's output
                            discretisation.
    gap_vs_reference_pct    float, % = 100 * (E_pred - E_ref) / E_ref, only
                            populated when the caller supplies a reference
                            computed on the SAME graph resolution. It is a
                            signed gap against a coarse Dijkstra reference,
                            NOT a regret against a proven optimum, so it is
                            NaN by default (see models/task2_planners/_common).
    feasible                bool, True iff every segment clears obstacles

These per-trajectory dicts are aggregated across the test routes of a case
into mean values which become the `summary.json` emitted by every planner
baseline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from data.task2_planner_routes import (
    GRAVITY_MPS2, MASS_KG, REF_VELOCITY, ENERGY_ALPHA, ENERGY_BETA,
    DX_DEFAULT, DZ_DEFAULT, PLANNER_MANIFEST_KIND, PLANNER_MANIFEST_NAME,
    PROVENANCE_KEY, sample_wind, segment_energy, trajectory_energy,
)

# The planner IE split must be the paper's IE split, so the held-out inflow
# directions are imported from data/splits.py rather than restated here: the
# two used to drift apart (the planner track selected on wind magnitude) and a
# duplicated literal would let them drift again. data/splits.py works on the
# case index while the planner track works on the route manifest, so only the
# constant is shared, not the splitting code.
from data.splits import IE_HELD_OUT_DIRECTIONS


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def trajectory_length(traj: np.ndarray) -> float:
    if traj.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum())


def _solid_distance_field(solid_mask: np.ndarray, dx: float, dz: float) -> np.ndarray:
    """Approximate Euclidean distance (m) from each voxel to the nearest solid.

    Uses scipy.ndimage.distance_transform_edt if available, otherwise returns a
    coarse Chebyshev proxy.
    """
    try:
        from scipy.ndimage import distance_transform_edt
        inv = ~solid_mask
        dist_vox = distance_transform_edt(inv, sampling=(dz, dx, dx))
        return dist_vox.astype("float32")
    except Exception:
        # Fallback: large number everywhere in fluid, 0 in solid (coarse).
        d = np.where(solid_mask, 0.0, 1e6).astype("float32")
        return d


def min_clearance(traj: np.ndarray, solid_mask: np.ndarray,
                  dx: float, dz: float,
                  _cache: dict | None = None) -> float:
    """Minimum distance from any waypoint on `traj` to the nearest obstacle."""
    if _cache is None or "dist_field" not in _cache:
        dist = _solid_distance_field(solid_mask, dx, dz)
        if _cache is not None:
            _cache["dist_field"] = dist
    else:
        dist = _cache["dist_field"]
    Z, Y, X = solid_mask.shape
    best = float("inf")
    for p in traj:
        xi = int(np.clip(p[0] / dx, 0, X - 1))
        yi = int(np.clip(p[1] / dx, 0, Y - 1))
        zi = int(np.clip(p[2] / dz, 0, Z - 1))
        best = min(best, float(dist[zi, yi, xi]))
    return best


def is_feasible(traj: np.ndarray, solid_mask: np.ndarray,
                dx: float, dz: float, n_sub: int = 5) -> bool:
    """Sub-sample each segment and check that no waypoint lies in a solid cell."""
    Z, Y, X = solid_mask.shape
    for k in range(traj.shape[0] - 1):
        for s in np.linspace(0.0, 1.0, n_sub):
            p = traj[k] * (1 - s) + traj[k + 1] * s
            xi = int(np.clip(p[0] / dx, 0, X - 1))
            yi = int(np.clip(p[1] / dx, 0, Y - 1))
            zi = int(np.clip(p[2] / dz, 0, Z - 1))
            if bool(solid_mask[zi, yi, xi]):
                return False
    return True


def sample_wind_along(field: np.ndarray, traj: np.ndarray,
                      dx: float, dz: float) -> np.ndarray:
    """Pre-sample wind vectors at each trajectory waypoint."""
    out = np.zeros_like(traj, dtype=np.float32)
    for k, p in enumerate(traj):
        out[k] = sample_wind(field, p, dx, dz)
    return out


# ---------------------------------------------------------------------------
# Robustness under Gaussian wind perturbation
# ---------------------------------------------------------------------------
# Fixed arclength spacing [m] every trajectory is resampled to before the gust
# is applied.
#
# Without the resampling the metric measured output discretisation rather than
# geometry. The drift at a waypoint is gust * tau and tau used to be the
# traversal time of the emitted segment, so on one physically identical 5 km
# corridor the score ran 1.000 / 0.305 / 0.010 / 0.235 / 0.405 / 0.615 / 0.835
# at 20 / 50 / 100 / 250 / 500 / 1000 / 2500 m waypoint spacing (sigma = 1.5
# m/s, 200 trials), i.e. it spanned the whole [0, 1] range on an unchanged
# route. That correlates with planner family: the grid planners emit one
# waypoint per dx = 20 m voxel step, the sampling planners emit a handful of
# waypoints per kilometre and the optimal-control planners emit one per
# timestep. Ranking on it would have ranked discretisation.
#
# After resampling every trajectory carries the same physical waypoint
# spacing, so tau is one number set by the vehicle rather than by the planner's
# output format, and no cap is needed. 50 m at 15 m/s cruise is 3.3 s, the
# right order for a decameter-scale wake eddy that the low-level controller has
# not yet rejected.
#
# Caveat: resampling drops the emitted vertices, so a route whose turns are
# sharper than 50 m is evaluated on the chord across the turn. That is a
# property of the geometry, not of the emitted point count, which is the point.
ROBUST_RESAMPLE_SPACING_M = 50.0


def resample_trajectory(traj: np.ndarray,
                        spacing_m: float = ROBUST_RESAMPLE_SPACING_M) -> np.ndarray:
    """Resample a polyline to a fixed arclength spacing by linear interpolation.

    The returned waypoints all lie exactly on the input polyline; only their
    number and spacing change. The segment count is rounded so the spacing is
    as close to ``spacing_m`` as an integer subdivision of the total length
    allows, and is at least 1, so a route shorter than one spacing keeps its
    two endpoints.
    """
    traj = np.asarray(traj, dtype="float64")
    if traj.ndim != 2 or traj.shape[0] < 2:
        return np.asarray(traj, dtype="float32")
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])   # drop duplicate waypoints
    traj = traj[keep]
    if traj.shape[0] < 2:
        return traj.astype("float32")
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0.0 or not np.isfinite(total):
        return traj[[0, -1]].astype("float32")
    n_seg = max(1, int(round(total / max(float(spacing_m), 1e-6))))
    s_new = np.linspace(0.0, total, n_seg + 1)
    out = np.empty((n_seg + 1, traj.shape[1]), dtype="float64")
    for d in range(traj.shape[1]):
        out[:, d] = np.interp(s_new, s, traj[:, d])
    return out.astype("float32")


def _gust_drift_times(traj: np.ndarray, v_ref: float) -> np.ndarray:
    """Per-waypoint time [s] over which an uncorrected gust displaces the
    vehicle.

    A gust that the low-level controller has not yet rejected pushes the
    vehicle sideways at roughly the gust speed, so the excursion at waypoint
    k is ``gust_k * tau_k``, with ``tau_k`` the traversal time of the shorter
    adjacent segment. Call this on a trajectory already passed through
    :func:`resample_trajectory`, where every segment is one fixed spacing long,
    so tau is constant and independent of how many waypoints the planner
    emitted. There is deliberately no cap: at the resampled spacing tau is a
    physical constant of the vehicle, not a quantity a planner can shrink.
    """
    K = traj.shape[0]
    if K < 2:
        return np.zeros(K, dtype="float32")
    seg_dt = np.linalg.norm(np.diff(traj, axis=0), axis=1) / max(v_ref, 1e-3)
    tau = np.empty(K, dtype="float64")
    tau[0] = seg_dt[0]
    tau[-1] = seg_dt[-1]
    if K > 2:
        tau[1:-1] = np.minimum(seg_dt[:-1], seg_dt[1:])
    return tau.astype("float32")


def robust_success_rate(traj: np.ndarray, field: np.ndarray,
                        solid_mask: np.ndarray, dx: float, dz: float,
                        sigma_gust_mps: float = 1.5, n_trials: int = 25,
                        energy_tol_ratio: float = 1.3,
                        v_ref: float = REF_VELOCITY,
                        seed: int = 0,
                        resample_spacing_m: float = ROBUST_RESAMPLE_SPACING_M) -> float:
    """Fraction of Gaussian gust realisations for which the trajectory is
    still feasible AND its energy stays within ``energy_tol_ratio`` times
    the nominal.

    The trajectory is first resampled to a fixed ``resample_spacing_m``
    arclength spacing (see :func:`resample_trajectory`), so the drift integral
    depends on the route's geometry and not on how many waypoints the planner
    happened to emit. Everything after that, the nominal energy included, is
    computed on the resampled polyline.

    Both checks are then made *under* the perturbed wind: the gust displaces
    the waypoints (drift = gust * tau, see :func:`_gust_drift_times`), obstacle
    clearance is tested on the displaced polyline, and the energy budget is
    recomputed on the displaced geometry with the gust-perturbed wind. The
    earlier version called ``is_feasible`` on the unperturbed trajectory
    inside the trial loop, so the metric was an exact copy of the nominal
    feasibility indicator (and 24 of the 25 calls were wasted compute).
    """
    if traj.shape[0] < 2 or n_trials <= 0:
        return 1.0
    # An already-infeasible route cannot be robust; short-circuit rather than
    # perturbing it n_trials times. This check is on the trajectory as emitted,
    # so it stays identical to the nominal feasibility flag.
    if not is_feasible(traj, solid_mask, dx, dz):
        return 0.0
    traj = resample_trajectory(traj, resample_spacing_m)
    if traj.shape[0] < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    base_wind = sample_wind_along(field, traj, dx, dz)
    base_energy = trajectory_energy(traj, base_wind, v_ref=v_ref)
    if base_energy <= 0:
        return 1.0
    tau = _gust_drift_times(traj, v_ref)[:, None]
    successes = 0
    for _ in range(n_trials):
        gust = rng.normal(0.0, sigma_gust_mps, size=base_wind.shape).astype("float32")
        perturbed_traj = (traj + gust * tau).astype("float32")
        perturbed_wind = base_wind + gust
        e = trajectory_energy(perturbed_traj, perturbed_wind, v_ref=v_ref)
        feasible = is_feasible(perturbed_traj, solid_mask, dx, dz)
        if feasible and e <= energy_tol_ratio * base_energy:
            successes += 1
    return successes / n_trials


# ---------------------------------------------------------------------------
# Per-trajectory evaluator
# ---------------------------------------------------------------------------
def evaluate_trajectory(traj: np.ndarray, field: np.ndarray,
                        solid_mask: np.ndarray, dx: float, dz: float,
                        v_ref: float = REF_VELOCITY,
                        sigma_gust_mps: float = 1.5,
                        n_robust_trials: int = 25,
                        reference_energy: float | None = None,
                        _cache: dict | None = None) -> dict:
    traj = np.asarray(traj, dtype=np.float32)
    if traj.ndim != 2 or traj.shape[1] != 3 or traj.shape[0] < 2:
        return {"total_energy": float("inf"), "length": 0.0,
                "min_clearance": 0.0, "time_to_reach": float("inf"),
                "robust_success_rate": 0.0,
                "gap_vs_reference_pct": float("nan"),
                "feasible": False}
    winds = sample_wind_along(field, traj, dx, dz)
    energy = trajectory_energy(traj, winds, v_ref=v_ref)
    length = trajectory_length(traj)
    feasible = is_feasible(traj, solid_mask, dx, dz)
    clearance = min_clearance(traj, solid_mask, dx, dz, _cache=_cache)
    t_reach = length / max(v_ref, 1e-3)
    rsr = robust_success_rate(traj, field, solid_mask, dx, dz,
                              sigma_gust_mps=sigma_gust_mps,
                              n_trials=n_robust_trials,
                              v_ref=v_ref)
    # Signed gap against whatever reference the caller supplied. The caller is
    # responsible for only supplying a reference built on the same graph
    # resolution, because the coarse Dijkstra reference is not an optimum and
    # a finer planner legitimately beats it (a negative "regret").
    gap = float("nan")
    if reference_energy is not None and reference_energy > 0:
        gap = 100.0 * (energy - reference_energy) / reference_energy
    return {"total_energy": float(energy),
            "length": float(length),
            "min_clearance": float(clearance),
            "time_to_reach": float(t_reach),
            "robust_success_rate": float(rsr),
            "gap_vs_reference_pct": float(gap),
            "feasible": bool(feasible)}


def aggregate(per_traj: Sequence[dict]) -> dict:
    """Mean of the per-trajectory dicts, plus feasibility fraction."""
    if not per_traj:
        return {"total_energy": float("nan"), "length": 0.0,
                "min_clearance": 0.0, "time_to_reach": 0.0,
                "robust_success_rate": 0.0,
                "gap_vs_reference_pct": float("nan"),
                "feasibility_rate": 0.0, "n_traj": 0}
    arr = {k: np.array([d.get(k, float("nan")) for d in per_traj], dtype="float64")
           for k in ("total_energy", "length", "min_clearance",
                     "time_to_reach", "robust_success_rate",
                     "gap_vs_reference_pct")}
    feas = np.array([bool(d.get("feasible", False)) for d in per_traj])
    # An all-NaN gap column (the default, since no same-resolution reference is
    # supplied) must aggregate to NaN rather than raising a RuntimeWarning-only
    # empty-slice mean.
    out = {k: (float(np.nanmean(v)) if np.any(np.isfinite(v)) else float("nan"))
           for k, v in arr.items()}
    out["feasibility_rate"] = float(feas.mean())
    out["n_traj"] = int(len(per_traj))
    return out


# ---------------------------------------------------------------------------
# Dataset / split plumbing
# ---------------------------------------------------------------------------
def load_case(pt_path: Path) -> dict:
    """Load a per-case planner route payload and return it as numpy arrays."""
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    return {
        "starts": payload["starts"].numpy().astype("float32"),
        "ends": payload["ends"].numpy().astype("float32"),
        "field": payload["field"].numpy().astype("float32"),
        "solid_mask": payload["solid_mask"].numpy().astype(bool),
        "dx": float(payload["dx"]), "dz": float(payload["dz"]),
        "domain_m": tuple(payload.get("domain_m", (
            payload["field"].shape[3] * float(payload["dx"]),
            payload["field"].shape[2] * float(payload["dx"]),
            payload["field"].shape[1] * float(payload["dz"])))),
        "city": str(payload["city"]),
        "case_id": str(payload["case_id"]),
        "physics": payload.get("physics", {"alpha": ENERGY_ALPHA,
                                           "beta": ENERGY_BETA,
                                           "mass_kg": MASS_KG,
                                           "v_ref": REF_VELOCITY,
                                           "gravity": GRAVITY_MPS2}),
    }


def check_manifest_provenance(payload: dict, manifest: Path) -> dict:
    """Validate the provenance stamp written by data/task2_planner_routes.py.

    The planner cache used to be written as cache/task4/task4_manifest.json.
    After the task renumbering that name belongs to the site-ranking track
    (data/task4_sites.py writes task4_manifest.json and every configs/task4/
    yaml reads cache/task4/task4_manifest.json), while the retired planner
    route cache still physically sits in cache/task4 on the run server. The
    same path can therefore mean either track, so a config left pointing at it
    would silently score the retired 16-case corpus. Fail loudly instead.
    """
    prov = payload.get(PROVENANCE_KEY)
    if not isinstance(prov, dict) or not prov.get("kind"):
        # A Task 4 site manifest stamps its identity with top-level label keys
        # instead of a nested provenance dict, so name that case outright: it
        # is the most likely way a config ends up on the wrong manifest.
        if "label_fn" in payload or "n_sites" in payload:
            raise ValueError(
                f"Manifest {manifest} is a Task 4 site-ranking manifest "
                f"(label_fn={payload.get('label_fn')!r}) of the kind "
                f"data/task4_sites.py writes, not a planner route manifest. "
                f"Regenerate the planner routes with `python -m "
                f"data.task2_planner_routes --index <shanghai_index.json> "
                f"--out <cache>/task2_planners` and point the config's "
                f"`manifest` key at "
                f"<cache>/task2_planners/{PLANNER_MANIFEST_NAME}.")
        raise ValueError(
            f"Planner route manifest {manifest} carries no '{PROVENANCE_KEY}' "
            f"stamp. An unstamped cache/task4/task4_manifest.json is either "
            f"the retired pre-renumbering planner route cache or a Task 4 "
            f"site manifest, and this track accepts neither. Regenerate the "
            f"planner routes with `python -m data.task2_planner_routes "
            f"--index <shanghai_index.json> --out <cache>/task2_planners` and "
            f"point the config's `manifest` key at "
            f"<cache>/task2_planners/{PLANNER_MANIFEST_NAME}.")
    if prov.get("kind") != PLANNER_MANIFEST_KIND:
        raise ValueError(
            f"Manifest {manifest} is of kind '{prov.get('kind')}', not "
            f"'{PLANNER_MANIFEST_KIND}'. The planner track needs the route "
            f"manifest produced by data/task2_planner_routes.py, not a site "
            f"or sensor manifest.")
    return prov


def load_manifest(manifest: Path) -> list[dict]:
    import json
    with manifest.open() as f:
        m = json.load(f)
    check_manifest_provenance(m, manifest)
    root = manifest.parent
    cases = []
    for entry in m["cases"]:
        p = root / entry["out"] if not Path(entry["out"]).is_absolute() else Path(entry["out"])
        if not p.exists():
            p = Path(entry["out"])
        payload = load_case(p)
        payload["manifest_entry"] = entry
        cases.append(payload)
    return cases


def _case_wind_direction(case: dict) -> float:
    entry = case.get("manifest_entry") or {}
    if "wind_direction" not in entry:
        raise KeyError(
            "Planner route manifest entries carry no 'wind_direction', so the "
            "IE split cannot hold out inflow directions "
            f"{IE_HELD_OUT_DIRECTIONS} the way data/splits.py does. Regenerate "
            "the route cache with the current data/task2_planner_routes.py, "
            "which propagates wind_direction from the case index.")
    return float(entry["wind_direction"])


def split_cases(cases: Sequence[dict], split: str, held_out_city: str, seed: int) -> dict[str, list[int]]:
    """Planner-track splits operate at the case level (one direction case)."""
    import random
    rng = random.Random(seed)
    n = len(cases)
    if split == "ID":
        idx = list(range(n)); rng.shuffle(idx)
        return {"train": idx[: int(0.70 * n)],
                "val":   idx[int(0.70 * n): int(0.85 * n)],
                "test":  idx[int(0.85 * n):]}
    if split == "CC":
        assert held_out_city, "CC split requires held_out_city"
        tr, va, te = [], [], []
        for i, c in enumerate(cases):
            if c["city"].lower() == held_out_city.lower():
                te.append(i)
            else:
                (va if rng.random() < 0.15 else tr).append(i)
        return {"train": tr, "val": va, "test": te}
    if split == "IE":
        # IE = held-out inflow directions, identical to data/splits.py: hold out
        # the 90 and 270 deg inflow directions. At 22.5 deg solve spacing both
        # are bracketed by trained neighbours, so this is directional
        # interpolation, not extrapolation (data.splits.SPLIT_LABELS is the
        # single source of truth for the wording). The previous rule selected the test
        # set as the cases whose mean horizontal wind magnitude exceeded the
        # 90th percentile, i.e. it selected on exactly the quantity that drives
        # the reported energy, and it made "IE" mean two different things in
        # one codebase.
        tr, va, te = [], [], []
        for i, c in enumerate(cases):
            if _case_wind_direction(c) in set(IE_HELD_OUT_DIRECTIONS):
                te.append(i)
            else:
                (va if rng.random() < 0.15 else tr).append(i)
        # Guarantee at least 2 val cases (mirrors data/splits.py).
        while len(va) < 2 and len(tr) > 2:
            va.append(tr.pop(rng.randrange(len(tr))))
        return {"train": tr, "val": va, "test": te}
    raise ValueError(f"Unknown split: {split}")


# ---------------------------------------------------------------------------
# End-to-end evaluator used by every baseline
# ---------------------------------------------------------------------------
def run_planner_over_split(plan_fn, cases: Sequence[dict], test_indices: Sequence[int],
                           v_ref: float = REF_VELOCITY,
                           sigma_gust_mps: float = 1.5,
                           n_robust_trials: int = 25,
                           reference_energies: dict[tuple, float] | None = None,
                           extra_plan_kwargs: dict | None = None) -> dict:
    """Run a planner ``plan_fn(case, p_s, p_e, **kwargs) -> (K, 3) array`` over
    every (start, end) pair in every case of ``test_indices``. Returns
    aggregated metrics + the raw per-trajectory records.
    """
    extra_plan_kwargs = extra_plan_kwargs or {}
    records = []
    for ci in test_indices:
        case = cases[ci]
        cache: dict = {}
        for k in range(case["starts"].shape[0]):
            p_s = case["starts"][k]; p_e = case["ends"][k]
            try:
                traj = plan_fn(case, p_s, p_e, **extra_plan_kwargs)
            except Exception:
                traj = np.stack([p_s, p_e], axis=0)
            traj = np.asarray(traj, dtype=np.float32)
            ref_energy = None
            if reference_energies is not None:
                ref_energy = reference_energies.get((case["case_id"], k), None)
            r = evaluate_trajectory(traj, case["field"], case["solid_mask"],
                                    case["dx"], case["dz"], v_ref=v_ref,
                                    sigma_gust_mps=sigma_gust_mps,
                                    n_robust_trials=n_robust_trials,
                                    reference_energy=ref_energy,
                                    _cache=cache)
            r["case_id"] = case["case_id"]; r["pair"] = k
            records.append(r)
    return {"agg": aggregate(records), "records": records}


def load_coarse_reference(path: Path | None) -> dict[tuple, float]:
    """Load a map of (case_id, pair_idx) -> reference energy.

    The b4g baseline writes this file after running. Unless Gurobi actually
    solved the MILP, the reference is an energy-weighted Dijkstra path on the
    *coarsened* graph, which is optimal for that graph but not for the full
    resolution grid, hence the honest name ``dijkstra_coarse_reference``.
    Callers must only feed it to a baseline evaluated on the same graph
    resolution; otherwise the resulting gap is not a regret.
    """
    if path is None or not Path(path).exists():
        return {}
    import json
    with Path(path).open() as f:
        payload = json.load(f)
    out: dict[tuple, float] = {}
    for item in payload.get("records", []):
        out[(str(item["case_id"]), int(item["pair"]))] = float(item["total_energy"])
    return out
