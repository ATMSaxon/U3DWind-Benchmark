"""B4j: Model Predictive Control with a 10-step receding horizon."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._common import finalise, grid_shape
from data.task2_planner_routes import sample_wind, segment_energy


def _mpc_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
              horizon: int = 10, n_candidates: int = 24,
              step_size: float = 50.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z, Y, X = grid_shape(case)
    cur = p_s.astype(np.float32)
    traj = [cur.copy()]
    max_iter = 80
    for _ in range(max_iter):
        if float(np.linalg.norm(cur - p_e)) < step_size:
            break
        # Sample a batch of candidate directions biased toward p_e.
        candidates = []
        for _ in range(n_candidates):
            dir_goal = (p_e - cur)
            dir_goal = dir_goal / max(np.linalg.norm(dir_goal), 1e-6)
            jitter = rng.normal(0.0, 0.4, size=3); jitter /= max(np.linalg.norm(jitter), 1e-6)
            d = dir_goal * 0.7 + jitter * 0.3
            d = d / max(np.linalg.norm(d), 1e-6)
            candidates.append(d)
        best_cost = float("inf"); best_next = cur + (p_e - cur) / max(np.linalg.norm(p_e - cur), 1e-6) * step_size
        for d in candidates:
            # Roll out an H-step straight plan along this direction.
            roll = [cur.copy()]
            x = cur.copy()
            for h in range(horizon):
                # Blend with goal direction more aggressively deeper in horizon
                mix = 0.5 + 0.5 * (h / max(horizon - 1, 1))
                goal_dir = p_e - x
                goal_dir = goal_dir / max(np.linalg.norm(goal_dir), 1e-6)
                d_eff = (1 - mix) * d + mix * goal_dir
                d_eff = d_eff / max(np.linalg.norm(d_eff), 1e-6)
                x = x + d_eff * step_size
                xi = int(np.clip(x[0] / case["dx"], 0, X - 1))
                yi = int(np.clip(x[1] / case["dx"], 0, Y - 1))
                zi = int(np.clip(x[2] / case["dz"], 0, Z - 1))
                if case["solid_mask"][zi, yi, xi]:
                    roll = None
                    break
                roll.append(x.copy())
            if roll is None:
                continue
            # Cost = rollout energy + terminal distance to goal
            cost = 0.0
            for i in range(len(roll) - 1):
                w0 = sample_wind(case["field"], roll[i], case["dx"], case["dz"])
                w1 = sample_wind(case["field"], roll[i + 1], case["dx"], case["dz"])
                cost += segment_energy(roll[i], roll[i + 1], w0, w1)
            cost += float(np.linalg.norm(roll[-1] - p_e))
            if cost < best_cost:
                best_cost = cost
                best_next = roll[1]
        cur = best_next
        traj.append(cur.copy())
    traj.append(p_e.astype(np.float32))
    return np.stack(traj, axis=0)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("mpc", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_mpc_plan,
                    extra_plan_kwargs={"horizon": int(cfg.get("horizon", 10)),
                                       "n_candidates": int(cfg.get("n_candidates", 24)),
                                       "step_size": float(cfg.get("step_size", 50.0)),
                                       "seed": int(seed)})
