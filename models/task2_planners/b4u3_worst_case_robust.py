"""B4u3: Worst-case robust planner with bounded wind perturbation.

Solves the min-max

    min_pi max_{||du||_inf <= rho} E[pi; u + du]

on the discretised grid. We upper-bound the worst-case perturbation of
each edge energy by perturbing the wind along the axis that maximises
the segment cost (closed-form since segment_energy is convex in u_rel),
then run energy-weighted Dijkstra with these inflated edge costs.
"""
from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from ._common import (finalise, grid_shape, to_voxel, to_metric,
                      neighbours_26, coarsen_case)
from data.task2_planner_routes import (sample_wind, segment_energy, REF_VELOCITY)


def _worst_case_edge(case: dict, p0: np.ndarray, p1: np.ndarray,
                     rho: float) -> float:
    w0 = sample_wind(case["field"], p0, case["dx"], case["dz"])
    w1 = sample_wind(case["field"], p1, case["dx"], case["dz"])
    dr = p1 - p0
    n = float(np.linalg.norm(dr))
    if n < 1e-6:
        return 0.0
    direction = dr / n
    v_vehicle = direction * REF_VELOCITY
    u_rel0 = w0 - v_vehicle; u_rel1 = w1 - v_vehicle
    wc_w0 = w0 + rho * np.sign(u_rel0)
    wc_w1 = w1 + rho * np.sign(u_rel1)
    return segment_energy(p0, p1, wc_w0, wc_w1)


def _worst_case_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                        rho: float) -> np.ndarray:
    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]
    src = to_voxel(p_s, case); tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0)
    dist: dict = {src: 0.0}; prev: dict = {src: None}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == tgt:
            break
        if d > dist.get(u, float("inf")):
            continue
        pu = to_metric(u, case)
        for v in neighbours_26(*u, Z, Y, X):
            if solid[v]:
                continue
            pv = to_metric(v, case)
            e = _worst_case_edge(case, pu, pv, rho)
            nd = d + e
            if nd < dist.get(v, float("inf")):
                dist[v] = nd; prev[v] = u
                heapq.heappush(pq, (nd, v))
    if tgt not in dist:
        return np.stack([p_s, p_e], axis=0)
    path = [tgt]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    path.reverse()
    pts = [p_s] + [to_metric(v, case) for v in path[1:-1]] + [p_e]
    return np.stack(pts, axis=0).astype(np.float32)


def _worst_case_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                     rho: float = 2.0,
                     coarsen_xy: int = 4, coarsen_z: int = 1) -> np.ndarray:
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    return _worst_case_on_grid(coarse, p_s, p_e, rho)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("worst_case_robust", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_worst_case_plan,
                    extra_plan_kwargs={
                        "rho": float(cfg.get("rho", 2.0)),
                        "coarsen_xy": int(cfg.get("coarsen_xy", 4)),
                        "coarsen_z": int(cfg.get("coarsen_z", 1)),
                    },
                    extra={"rho": float(cfg.get("rho", 2.0))})
