"""B4h: Dynamic programming on the discretised 3D state space.

Value-iteration over a (Z, Y, X) grid with 26-neighbour transitions,
where the terminal cost is the energy to reach ``p_e``. Converges to the
globally optimal energy plan on the discretised graph. Equivalent to
energy-weighted Dijkstra.
"""
from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from ._common import (finalise, grid_shape, to_voxel, to_metric,
                      neighbours_26, coarsen_case)
from data.task2_planner_routes import sample_wind, segment_energy


def _dp_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray) -> np.ndarray:
    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]; field = case["field"]
    dx, dz = case["dx"], case["dz"]
    src = to_voxel(p_s, case); tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0)
    # Backward Dijkstra from tgt.
    V: dict = {tgt: 0.0}
    succ: dict = {tgt: None}
    pq: list[tuple[float, tuple]] = [(0.0, tgt)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > V.get(u, float("inf")):
            continue
        pu = to_metric(u, case)
        w_u = sample_wind(field, pu, dx, dz)
        for v in neighbours_26(*u, Z, Y, X):
            if solid[v]:
                continue
            pv = to_metric(v, case)
            w_v = sample_wind(field, pv, dx, dz)
            e = segment_energy(pv, pu, w_v, w_u)
            nd = d + e
            if nd < V.get(v, float("inf")):
                V[v] = nd; succ[v] = u
                heapq.heappush(pq, (nd, v))
    if src not in V:
        return np.stack([p_s, p_e], axis=0)
    # Unroll greedy policy from src using succ[].
    path = [src]
    while path[-1] != tgt:
        nxt = succ.get(path[-1])
        if nxt is None:
            break
        path.append(nxt)
    pts = [p_s] + [to_metric(v, case) for v in path[1:-1]] + [p_e]
    return np.stack(pts, axis=0).astype(np.float32)


def _dp_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
             coarsen_xy: int = 4, coarsen_z: int = 1) -> np.ndarray:
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    return _dp_on_grid(coarse, p_s, p_e)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("dp", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_dp_plan,
                    extra_plan_kwargs={
                        "coarsen_xy": int(cfg.get("coarsen_xy", 4)),
                        "coarsen_z": int(cfg.get("coarsen_z", 1)),
                    })
