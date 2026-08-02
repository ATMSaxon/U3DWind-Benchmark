"""B4e: RRT* with energy cost (5000 samples by default)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._common import finalise, grid_shape
from data.task2_planner_routes import sample_wind, segment_energy


def _valid_point(case: dict, p: np.ndarray) -> bool:
    Z, Y, X = grid_shape(case)
    xi = int(p[0] / case["dx"]); yi = int(p[1] / case["dx"]); zi = int(p[2] / case["dz"])
    if not (0 <= xi < X and 0 <= yi < Y and 0 <= zi < Z):
        return False
    return not bool(case["solid_mask"][zi, yi, xi])


def _collision_free(case: dict, a: np.ndarray, b: np.ndarray, n: int = 5) -> bool:
    for s in np.linspace(0.0, 1.0, n):
        if not _valid_point(case, a * (1 - s) + b * s):
            return False
    return True


def _edge_cost(case: dict, a: np.ndarray, b: np.ndarray) -> float:
    w0 = sample_wind(case["field"], a, case["dx"], case["dz"])
    w1 = sample_wind(case["field"], b, case["dx"], case["dz"])
    return segment_energy(a, b, w0, w1)


def _rrt_star(case: dict, p_s: np.ndarray, p_e: np.ndarray,
              n_samples: int = 5000, step: float = 60.0,
              goal_bias: float = 0.1,
              informed: bool = False,
              seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Lx, Ly, Lz = case["domain_m"]
    nodes: list[np.ndarray] = [p_s.astype(np.float32)]
    parent: list[int] = [-1]
    cost: list[float] = [0.0]
    best_goal_idx = -1
    best_goal_cost = np.inf

    def sample_free() -> np.ndarray:
        if rng.random() < goal_bias:
            return p_e.copy()
        if informed and best_goal_idx >= 0:
            # Sample an ellipsoid aligned with the (p_s, p_e) axis, biased
            # toward low-wind-magnitude cells.
            centre = 0.5 * (p_s + p_e)
            radius = 0.5 * float(np.linalg.norm(p_e - p_s))
            for _ in range(50):
                off = rng.normal(0.0, 1.0, size=3)
                off = off / max(np.linalg.norm(off), 1e-6) * radius * rng.random()
                cand = centre + off
                cand[2] = np.clip(cand[2], 0.0, Lz - 1.0)
                if _valid_point(case, cand):
                    return cand.astype(np.float32)
        return np.array([rng.uniform(0, Lx), rng.uniform(0, Ly),
                         rng.uniform(0, Lz)], dtype=np.float32)

    for _ in range(n_samples):
        x_rand = sample_free()
        arr = np.stack(nodes, axis=0)
        idx = int(np.argmin(np.linalg.norm(arr - x_rand, axis=1)))
        x_near = nodes[idx]
        direction = x_rand - x_near
        dd = float(np.linalg.norm(direction))
        if dd < 1e-3:
            continue
        x_new = x_near + direction * (min(step, dd) / dd)
        if not _valid_point(case, x_new) or not _collision_free(case, x_near, x_new):
            continue
        # Choose parent within radius
        radius = max(step * 1.5, 30.0)
        dists = np.linalg.norm(arr - x_new, axis=1)
        neighbours = np.where(dists < radius)[0].tolist()
        best_parent = idx
        best_cost = cost[idx] + _edge_cost(case, x_near, x_new)
        for ni in neighbours:
            if _collision_free(case, nodes[ni], x_new):
                c = cost[ni] + _edge_cost(case, nodes[ni], x_new)
                if c < best_cost:
                    best_cost = c; best_parent = ni
        nodes.append(x_new); parent.append(best_parent); cost.append(best_cost)
        new_idx = len(nodes) - 1
        # Rewire
        for ni in neighbours:
            if ni == best_parent:
                continue
            if _collision_free(case, x_new, nodes[ni]):
                c = best_cost + _edge_cost(case, x_new, nodes[ni])
                if c < cost[ni]:
                    cost[ni] = c; parent[ni] = new_idx
        # Try connect-to-goal
        if float(np.linalg.norm(x_new - p_e)) < step and _collision_free(case, x_new, p_e):
            c = best_cost + _edge_cost(case, x_new, p_e)
            if c < best_goal_cost:
                best_goal_cost = c; best_goal_idx = new_idx
    if best_goal_idx < 0:
        return np.stack([p_s, p_e], axis=0)
    path_idx = [best_goal_idx]
    while parent[path_idx[-1]] != -1:
        path_idx.append(parent[path_idx[-1]])
    path_idx.reverse()
    pts = [nodes[i] for i in path_idx] + [p_e.astype(np.float32)]
    return np.stack(pts, axis=0).astype(np.float32)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("rrtstar", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_rrt_star,
                    extra_plan_kwargs={"n_samples": int(cfg.get("n_samples", 5000)),
                                       "step": float(cfg.get("step", 60.0)),
                                       "goal_bias": float(cfg.get("goal_bias", 0.1)),
                                       "seed": int(seed)})
