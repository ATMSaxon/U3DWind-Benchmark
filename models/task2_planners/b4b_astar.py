"""B4b: A* with Euclidean heuristic ignoring wind (geometric shortest path)."""
from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from ._common import (finalise, grid_shape, to_voxel, to_metric,
                      neighbours_26, coarsen_case)


def _astar_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                   wind_aware: bool = False) -> np.ndarray:
    from data.task2_planner_routes import sample_wind, segment_energy

    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]
    field = case["field"]; dx, dz = case["dx"], case["dz"]
    src = to_voxel(p_s, case); tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0)

    p_tgt_metric = to_metric(tgt, case)

    def h(u: tuple[int, int, int]) -> float:
        return float(np.linalg.norm(to_metric(u, case) - p_tgt_metric))

    g = {src: 0.0}
    prev: dict[tuple[int, int, int], tuple[int, int, int] | None] = {src: None}
    pq: list[tuple[float, tuple[int, int, int]]] = [(h(src), src)]
    closed: set = set()
    while pq:
        _, u = heapq.heappop(pq)
        if u == tgt:
            break
        if u in closed:
            continue
        closed.add(u)
        pu = to_metric(u, case)
        if wind_aware:
            w_u = sample_wind(field, pu, dx, dz)
        for v in neighbours_26(*u, Z, Y, X):
            if solid[v]:
                continue
            pv = to_metric(v, case)
            if wind_aware:
                w_v = sample_wind(field, pv, dx, dz)
                step = segment_energy(pu, pv, w_u, w_v)
            else:
                step = float(np.linalg.norm(pu - pv))
            nd = g[u] + step
            if nd < g.get(v, np.inf):
                g[v] = nd; prev[v] = u
                heapq.heappush(pq, (nd + h(v), v))
    if tgt not in g:
        return np.stack([p_s, p_e], axis=0)
    path = [tgt]
    while path[-1] != src:
        nxt = prev[path[-1]]
        if nxt is None:
            break
        path.append(nxt)
    path.reverse()
    pts = [p_s] + [to_metric(v, case) for v in path[1:-1]] + [p_e]
    return np.stack(pts, axis=0).astype(np.float32)


def _astar(case: dict, p_s: np.ndarray, p_e: np.ndarray,
           wind_aware: bool = False,
           coarsen_xy: int = 4, coarsen_z: int = 1) -> np.ndarray:
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    return _astar_on_grid(coarse, p_s, p_e, wind_aware=wind_aware)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("astar", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_astar,
                    extra_plan_kwargs={
                        "wind_aware": False,
                        "coarsen_xy": int(cfg.get("coarsen_xy", 4)),
                        "coarsen_z": int(cfg.get("coarsen_z", 1)),
                    })
