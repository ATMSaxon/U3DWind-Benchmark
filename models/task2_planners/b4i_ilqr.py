"""B4i: iLQR direct trajectory optimisation on a K-waypoint trajectory.

We treat the trajectory as K=30 free waypoints between p_s and p_e,
initialise it as a straight line, and run a simple gradient-descent-style
iLQR update (50 iterations) driving down the total energy plus a soft
obstacle-clearance penalty.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._common import finalise, grid_shape
from data.task2_planner_routes import sample_wind, trajectory_energy


def _ilqr_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
               n_waypoints: int = 30, n_iter: int = 50,
               lr: float = 8.0, clearance_weight: float = 1e3) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n_waypoints, dtype=np.float32)
    traj = p_s[None, :] * (1 - ts)[:, None] + p_e[None, :] * ts[:, None]
    traj = traj.copy()
    Z, Y, X = grid_shape(case)

    def cost(t: np.ndarray) -> float:
        winds = np.stack([sample_wind(case["field"], p, case["dx"], case["dz"])
                          for p in t], axis=0)
        e = trajectory_energy(t, winds)
        # Obstacle penalty: penalise waypoints that land on solid cells.
        pen = 0.0
        for p in t[1:-1]:
            xi = int(np.clip(p[0] / case["dx"], 0, X - 1))
            yi = int(np.clip(p[1] / case["dx"], 0, Y - 1))
            zi = int(np.clip(p[2] / case["dz"], 0, Z - 1))
            if case["solid_mask"][zi, yi, xi]:
                pen += 1.0
        return float(e + clearance_weight * pen)

    eps = 2.0
    for _ in range(n_iter):
        base = cost(traj)
        grad = np.zeros_like(traj)
        # Finite-difference gradients on free (inner) waypoints only.
        for k in range(1, n_waypoints - 1):
            for d in range(3):
                t_plus = traj.copy(); t_plus[k, d] += eps
                grad[k, d] = (cost(t_plus) - base) / eps
        step = lr * grad / (np.linalg.norm(grad) + 1e-6)
        traj = traj - step
        traj[0] = p_s; traj[-1] = p_e
    return traj.astype(np.float32)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("ilqr", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_ilqr_plan,
                    extra_plan_kwargs={"n_waypoints": int(cfg.get("n_waypoints", 30)),
                                       "n_iter": int(cfg.get("n_iter", 50)),
                                       "lr": float(cfg.get("lr", 8.0)),
                                       "clearance_weight": float(cfg.get("clearance_weight", 1e3))})
