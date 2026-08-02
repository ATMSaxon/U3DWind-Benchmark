"""B4d: D*-Lite with periodic replanning under a refreshed wind snapshot.

Every ``replan_every`` fraction of planned-path progress the planner
re-queries the wind field (with a zero-mean Gaussian gust perturbation
drawn from a frozen seed) and re-runs a wind-aware A* from the current
position to the goal. The concatenation of segment plans is returned as
the realised trajectory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._common import finalise, coarsen_case
from .b4b_astar import _astar_on_grid


def _dstar_lite(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                replan_every: float = 0.20,
                perturb_sigma: float = 0.5,
                coarsen_xy: int = 4,
                coarsen_z: int = 1,
                seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = coarsen_case(case, factor_xy=coarsen_xy, factor_z=coarsen_z)
    field_raw = coarse["field"]
    original_field = field_raw.copy()
    out = [p_s.astype(np.float32)]
    cur = p_s.copy()
    max_iter = 8
    for _ in range(max_iter):
        # Refresh wind with a mild Gaussian perturbation to simulate a new
        # observation at the current replan instant.
        coarse["field"] = original_field + rng.normal(
            0.0, perturb_sigma, size=original_field.shape).astype("float32")
        path = _astar_on_grid(coarse, cur, p_e, wind_aware=True)
        # Travel only ``replan_every`` of the remaining length then replan.
        if path.shape[0] < 2:
            break
        d = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total = float(d.sum())
        target = replan_every * total
        acc = 0.0
        advanced = False
        for k in range(1, path.shape[0]):
            acc += float(np.linalg.norm(path[k] - path[k - 1]))
            out.append(path[k].astype(np.float32))
            if acc >= target:
                cur = path[k].copy()
                advanced = True
                break
        if not advanced:
            cur = path[-1].copy()
        if np.linalg.norm(cur - p_e) < max(coarse["dx"], coarse["dz"]):
            break
    coarse["field"] = original_field
    if not np.allclose(out[-1], p_e):
        out.append(p_e.astype(np.float32))
    return np.stack(out, axis=0)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("dstar_lite", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_dstar_lite,
                    extra_plan_kwargs={"replan_every": float(cfg.get("replan_every", 0.20)),
                                       "perturb_sigma": float(cfg.get("perturb_sigma", 0.5)),
                                       "coarsen_xy": int(cfg.get("coarsen_xy", 4)),
                                       "coarsen_z": int(cfg.get("coarsen_z", 1)),
                                       "seed": int(seed)})
