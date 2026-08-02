"""Shared helpers for every Task 2 planner baseline.

Everything funnels through :func:`finalise`:
    1. Run the planner over the test split via ``run_planner_over_split``.
    2. Optionally load the b4g coarse reference energies, but ONLY when the
       config asserts the reference was built on the same graph resolution
       as this baseline (``reference_same_graph: true``). The b4g reference
       is an energy-weighted Dijkstra solution on a coarsened graph, not a
       proven optimum, so a finer planner beats it and the "regret" column
       goes negative. By default the gap column is therefore NaN, i.e.
       dropped.
    3. Compute ``energy_save_vs_baseline`` against the straight-line
       Dijkstra-uniform baseline (b4a) when that summary is on disk.
    4. Write ``summary.json`` + return the dict.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from data.task2_planner_eval import (
    load_manifest, run_planner_over_split, split_cases,
    load_coarse_reference, evaluate_trajectory,
)
from data.task2_planner_routes import REF_VELOCITY, sample_wind, segment_energy, trajectory_energy


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------
def grid_shape(case: dict) -> tuple[int, int, int]:
    return case["solid_mask"].shape  # (Z, Y, X)


def to_voxel(pos: np.ndarray, case: dict) -> tuple[int, int, int]:
    Z, Y, X = grid_shape(case)
    xi = int(np.clip(pos[0] / case["dx"], 0, X - 1))
    yi = int(np.clip(pos[1] / case["dx"], 0, Y - 1))
    zi = int(np.clip(pos[2] / case["dz"], 0, Z - 1))
    return zi, yi, xi



def resolve_manifest(cfg: dict) -> Path:
    """Relative ``manifest:`` paths are joined onto cache_root (config key,
    then LAAT_CACHE_ROOT), mirroring task4_vertiport._common.resolve_manifest
    and scripts/run_benchmark._index_path so the same config works on any
    machine's cache layout."""
    p = Path(cfg["manifest"])
    if not p.is_absolute():
        root = str(cfg.get("cache_root") or os.environ.get("LAAT_CACHE_ROOT", "") or "")
        if root:
            p = Path(root) / p
    return p

def to_metric(vox: tuple[int, int, int], case: dict) -> np.ndarray:
    zi, yi, xi = vox
    return np.array([(xi + 0.5) * case["dx"],
                     (yi + 0.5) * case["dx"],
                     (zi + 0.5) * case["dz"]], dtype=np.float32)


def neighbours_26(z: int, y: int, x: int, Z: int, Y: int, X: int) -> Iterable[tuple[int, int, int]]:
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx_ in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx_ == 0:
                    continue
                nz, ny, nx = z + dz, y + dy, x + dx_
                if 0 <= nz < Z and 0 <= ny < Y and 0 <= nx < X:
                    yield nz, ny, nx


def edge_energy(p0: np.ndarray, p1: np.ndarray, field: np.ndarray,
                dx: float, dz: float) -> float:
    w0 = sample_wind(field, p0, dx, dz)
    w1 = sample_wind(field, p1, dx, dz)
    return segment_energy(p0, p1, w0, w1)


# ---------------------------------------------------------------------------
# Coarsened case view
# ---------------------------------------------------------------------------
def coarsen_case(case: dict, factor_xy: int = 4, factor_z: int = 1) -> dict:
    """Return a down-sampled view of ``case`` where each voxel merges a
    ``factor_z x factor_xy x factor_xy`` block from the original grid.

    A block is solid if *any* original voxel in it is solid, and the wind
    field in the coarse voxel is taken from the block's central sample. The
    coarse grid uses multiplied dx / dz so metric positions remain unchanged.
    """
    solid = case["solid_mask"]
    field = case["field"]
    Z, Y, X = solid.shape
    fz = max(1, int(factor_z))
    fxy = max(1, int(factor_xy))
    cZ = (Z + fz - 1) // fz
    cY = (Y + fxy - 1) // fxy
    cX = (X + fxy - 1) // fxy
    # Pad to multiples so we can reshape + any-reduce in one shot
    pad_z = cZ * fz - Z; pad_y = cY * fxy - Y; pad_x = cX * fxy - X
    if pad_z or pad_y or pad_x:
        padded = np.pad(solid, ((0, pad_z), (0, pad_y), (0, pad_x)),
                        mode="constant", constant_values=False)
    else:
        padded = solid
    reshaped = padded.reshape(cZ, fz, cY, fxy, cX, fxy)
    new_solid = reshaped.any(axis=(1, 3, 5))
    # Field: central sample
    C = field.shape[0]
    zs = (np.arange(cZ) * fz + fz // 2).clip(0, Z - 1)
    ys = (np.arange(cY) * fxy + fxy // 2).clip(0, Y - 1)
    xs = (np.arange(cX) * fxy + fxy // 2).clip(0, X - 1)
    new_field = np.zeros((C, cZ, cY, cX), dtype=field.dtype)
    for c in range(C):
        new_field[c] = field[c][np.ix_(zs, ys, xs)]
    new_case = dict(case)
    new_case["solid_mask"] = new_solid
    new_case["field"] = new_field
    new_case["dx"] = float(case["dx"]) * fxy
    new_case["dz"] = float(case["dz"]) * fz
    return new_case


# ---------------------------------------------------------------------------
# Simple planners used as fallbacks
# ---------------------------------------------------------------------------
def straight_line(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                  n_steps: int = 30) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
    return p_s[None, :] * (1 - ts)[:, None] + p_e[None, :] * ts[:, None]


# ---------------------------------------------------------------------------
# Finalise / save summary
# ---------------------------------------------------------------------------
def _task_root(out_dir: Path) -> Path:
    # out_dir = runs/<task>/<baseline>/<split>/<seed>
    return out_dir.parent.parent.parent


# Name of the artifact b4g emits. It is a coarse-graph Dijkstra solution
# unless Gurobi actually closed the MILP, so it is not called milp_reference.
COARSE_REFERENCE_FILE = "dijkstra_coarse_reference.json"


def resolve_reference_path(cfg: dict, out_dir: Path) -> Path | None:
    explicit = cfg.get("reference_records_json")
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    root = _task_root(out_dir)
    # Prefer an exact per-split/seed match.
    split = out_dir.parent.name
    seed_dir = out_dir.name
    exact = root / "milp" / split / seed_dir / COARSE_REFERENCE_FILE
    if exact.exists():
        return exact
    candidates = list(root.rglob(f"milp/**/{COARSE_REFERENCE_FILE}"))
    return candidates[0] if candidates else None


def _load_baseline_reference(path: Path) -> dict[tuple, float]:
    """Load per-route baseline energy map from a records.json produced by
    ``run_planner_over_split`` (Dijkstra reference)."""
    with path.open() as f:
        recs = json.load(f)
    if isinstance(recs, dict):
        recs = recs.get("records", [])
    out: dict[tuple, float] = {}
    for item in recs:
        cid = str(item.get("case_id", ""))
        pair = int(item.get("pair", -1))
        e = item.get("total_energy", float("nan"))
        if np.isfinite(e) and e > 0:
            out[(cid, pair)] = float(e)
    return out


def resolve_baseline_reference(cfg: dict, out_dir: Path) -> tuple[dict[tuple, float], float | None]:
    """Return (per-route dijkstra energies, fleet-mean dijkstra energy).

    Accepts a config-supplied JSON, or falls back to searching the Task 4
    runs directory for the sibling ``dijkstra`` run.
    """
    explicit = cfg.get("baseline_records_json") or cfg.get("baseline_summary_json")
    mean: float | None = None
    per_route: dict[tuple, float] = {}
    if explicit:
        p = Path(explicit)
        if p.exists():
            if p.name == "records.json":
                per_route = _load_baseline_reference(p)
            else:
                try:
                    with p.open() as f:
                        mean = float(json.load(f).get("total_energy", float("nan")))
                except Exception:
                    mean = None
    root = _task_root(out_dir)
    split = out_dir.parent.name
    seed_dir = out_dir.name
    rec_p = root / "dijkstra" / split / seed_dir / "records.json"
    if not per_route and rec_p.exists():
        per_route = _load_baseline_reference(rec_p)
    sum_p = root / "dijkstra" / split / seed_dir / "summary.json"
    if mean is None and sum_p.exists():
        try:
            with sum_p.open() as f:
                mean = float(json.load(f).get("total_energy", float("nan")))
        except Exception:
            mean = None
    if per_route and mean is None:
        mean = float(np.mean(list(per_route.values())))
    return per_route, mean


def finalise(baseline_name: str, cfg: dict, split: str, held_out_city: str,
             seed: int, out_dir: Path, plan_fn: Callable,
             extra_plan_kwargs: dict | None = None,
             save_records: bool = True,
             extra: dict | None = None) -> dict:
    t0 = time.time()
    manifest = resolve_manifest(cfg)
    cases = load_manifest(manifest)
    splits = split_cases(cases, split, held_out_city, seed)
    # The b4g reference is a coarse-graph Dijkstra path, not an optimum, so a
    # gap against it is only meaningful for a baseline solved on the same
    # graph. Configs must opt in; otherwise the column stays NaN (dropped).
    same_graph = bool(cfg.get("reference_same_graph", False))
    reference_energies = (load_coarse_reference(resolve_reference_path(cfg, out_dir))
                          if same_graph else {})
    res = run_planner_over_split(
        plan_fn, cases, splits["test"],
        v_ref=float(cfg.get("v_ref", REF_VELOCITY)),
        sigma_gust_mps=float(cfg.get("sigma_gust_mps", 1.5)),
        n_robust_trials=int(cfg.get("n_robust_trials", 25)),
        reference_energies=reference_energies,
        extra_plan_kwargs=extra_plan_kwargs,
    )
    agg = res["agg"]
    agg["reference_kind"] = ("dijkstra_coarse_reference" if same_graph
                             else "none (gap column intentionally dropped)")
    # Energy-save vs Dijkstra baseline: prefer per-route ratio then mean.
    per_route_base, mean_base = resolve_baseline_reference(cfg, out_dir)
    if per_route_base:
        saves = []
        for r in res["records"]:
            key = (str(r.get("case_id", "")), int(r.get("pair", -1)))
            b = per_route_base.get(key)
            e = r.get("total_energy", float("nan"))
            if b and b > 0 and np.isfinite(e):
                saves.append(100.0 * (b - e) / b)
        agg["energy_save_vs_baseline_pct"] = float(np.mean(saves)) if saves else float("nan")
    elif mean_base and mean_base > 0 and np.isfinite(agg.get("total_energy", float("nan"))):
        agg["energy_save_vs_baseline_pct"] = float(
            100.0 * (mean_base - agg["total_energy"]) / mean_base)
    else:
        agg["energy_save_vs_baseline_pct"] = float("nan")
    # The Dijkstra baseline is itself the reference → zero save by construction.
    if baseline_name == "dijkstra" and not np.isfinite(agg["energy_save_vs_baseline_pct"]):
        agg["energy_save_vs_baseline_pct"] = 0.0
    agg["baseline"] = baseline_name
    agg["wallclock_s"] = float(time.time() - t0)
    if extra:
        agg.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2))
    if save_records:
        (out_dir / "records.json").write_text(json.dumps(res["records"], indent=2))
    return agg
