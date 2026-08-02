"""B4u2: Risk-averse MPC under Gaussian-process wind uncertainty.

Rebuilds a short receding horizon plan by sampling ``n_scenarios`` wind
perturbations (GP-like Gaussian noise with a spatial correlation length
``ell``) and minimising CVaR_alpha of the predicted rollout energy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._common import finalise, grid_shape
from data.task2_planner_routes import sample_wind, segment_energy


def _gp_perturbation(shape: tuple[int, ...], ell: float, sigma: float, rng) -> np.ndarray:
    """Very cheap smoothed noise: low-pass-filter white noise along the
    trajectory to simulate a spatially correlated wind error.
    """
    n = shape[0]; d = shape[1]
    raw = rng.normal(0.0, sigma, size=(n, d)).astype("float32")
    if n > 1 and ell > 1:
        k = max(int(round(ell)), 1)
        kernel = np.ones(k) / k
        smoothed = np.stack([np.convolve(raw[:, i], kernel, mode="same")
                             for i in range(d)], axis=-1)
        return smoothed.astype("float32")
    return raw


def _risk_mpc_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                   horizon: int = 10, n_scenarios: int = 16,
                   alpha: float = 0.9, sigma_w: float = 1.2,
                   ell: float = 3.0, step_size: float = 50.0,
                   seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z, Y, X = grid_shape(case)
    cur = p_s.astype(np.float32); traj = [cur.copy()]
    for _ in range(60):
        if float(np.linalg.norm(cur - p_e)) < step_size:
            break
        best = None; best_cvar = float("inf")
        for _ in range(24):
            # Random direction biased toward p_e
            goal_dir = (p_e - cur); goal_dir /= max(np.linalg.norm(goal_dir), 1e-6)
            jitter = rng.normal(0.0, 0.5, size=3); jitter /= max(np.linalg.norm(jitter), 1e-6)
            d0 = 0.65 * goal_dir + 0.35 * jitter
            d0 /= max(np.linalg.norm(d0), 1e-6)
            # Roll out H steps along this direction
            roll = [cur.copy()]; x = cur.copy(); ok = True
            for h in range(horizon):
                mix = 0.5 + 0.5 * (h / max(horizon - 1, 1))
                goal = (p_e - x) / max(np.linalg.norm(p_e - x), 1e-6)
                d_eff = (1 - mix) * d0 + mix * goal
                d_eff /= max(np.linalg.norm(d_eff), 1e-6)
                x = x + d_eff * step_size
                x[2] = np.clip(x[2], 5.0, case["domain_m"][2] - 1.0)
                xi = int(np.clip(x[0] / case["dx"], 0, X - 1))
                yi = int(np.clip(x[1] / case["dx"], 0, Y - 1))
                zi = int(np.clip(x[2] / case["dz"], 0, Z - 1))
                if case["solid_mask"][zi, yi, xi]:
                    ok = False; break
                roll.append(x.copy())
            if not ok:
                continue
            rollarr = np.stack(roll, axis=0)
            base_wind = np.stack([sample_wind(case["field"], p, case["dx"], case["dz"])
                                  for p in rollarr], axis=0)
            scenario_costs = []
            for _s in range(n_scenarios):
                noise = _gp_perturbation(base_wind.shape, ell, sigma_w, rng)
                winds = base_wind + noise
                total = 0.0
                for i in range(rollarr.shape[0] - 1):
                    total += segment_energy(rollarr[i], rollarr[i + 1],
                                            winds[i], winds[i + 1])
                scenario_costs.append(total)
            scenario_costs = np.array(scenario_costs)
            # CVaR_alpha of rollout cost
            thr = np.quantile(scenario_costs, alpha)
            tail = scenario_costs[scenario_costs >= thr]
            cvar = float(tail.mean()) if len(tail) else float(scenario_costs.mean())
            if cvar < best_cvar:
                best_cvar = cvar; best = rollarr[1]
        if best is None:
            best = cur + (p_e - cur) / max(np.linalg.norm(p_e - cur), 1e-6) * step_size
        cur = best
        traj.append(cur.copy())
    traj.append(p_e.astype(np.float32))
    return np.stack(traj, axis=0)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("risk_averse_mpc", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_risk_mpc_plan,
                    extra_plan_kwargs={"horizon": int(cfg.get("horizon", 10)),
                                       "n_scenarios": int(cfg.get("n_scenarios", 16)),
                                       "alpha": float(cfg.get("alpha", 0.9)),
                                       "sigma_w": float(cfg.get("sigma_w", 1.2)),
                                       "ell": float(cfg.get("ell", 3.0)),
                                       "step_size": float(cfg.get("step_size", 50.0)),
                                       "seed": int(seed)})
