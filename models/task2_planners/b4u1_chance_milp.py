"""B4u1: Chance-constrained MILP (CC-MILP).

Same MILP skeleton as B4g, but every edge energy is replaced by
    e_mean + z_alpha * e_std
where e_std is derived by sampling Gaussian gust perturbations of the
wind field along that edge. The quantile z_alpha is set from the
tail-risk budget ``epsilon`` (default 0.05).
"""
from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np

from ._common import (finalise, grid_shape, to_voxel, to_metric,
                      neighbours_26, coarsen_case)
from data.task2_planner_routes import sample_wind, segment_energy


def _cc_edge_cost(case: dict, p0: np.ndarray, p1: np.ndarray,
                  z_alpha: float, sigma_w: float, n_mc: int, rng) -> float:
    w0 = sample_wind(case["field"], p0, case["dx"], case["dz"])
    w1 = sample_wind(case["field"], p1, case["dx"], case["dz"])
    e0 = segment_energy(p0, p1, w0, w1)
    es = np.empty(n_mc, dtype=np.float32)
    noise = rng.normal(0.0, sigma_w, size=(n_mc, 2, 3)).astype("float32")
    for i in range(n_mc):
        es[i] = segment_energy(p0, p1, w0 + noise[i, 0], w1 + noise[i, 1])
    return float(e0 + z_alpha * es.std())


def _cc_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                z_alpha: float, sigma_w: float, n_mc: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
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
            e = _cc_edge_cost(case, pu, pv, z_alpha, sigma_w, n_mc, rng)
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


def _cc_milp_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                  epsilon: float = 0.05, sigma_w: float = 1.5,
                  n_mc: int = 4,
                  coarsen_xy: int = 6, coarsen_z: int = 1,
                  seed: int = 0) -> np.ndarray:
    z_alpha = float(abs(math.sqrt(2) * math.erf(1 - 2 * epsilon)))
    z_alpha = max(z_alpha, 1.65)
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    return _cc_on_grid(coarse, p_s, p_e, z_alpha, sigma_w, n_mc, seed)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("chance_milp", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_cc_milp_plan,
                    extra_plan_kwargs={"epsilon": float(cfg.get("epsilon", 0.05)),
                                       "sigma_w": float(cfg.get("sigma_w", 1.5)),
                                       "n_mc": int(cfg.get("n_mc", 4)),
                                       "coarsen_xy": int(cfg.get("coarsen_xy", 6)),
                                       "coarsen_z": int(cfg.get("coarsen_z", 1)),
                                       "seed": int(seed)},
                    extra={"epsilon": float(cfg.get("epsilon", 0.05))})
