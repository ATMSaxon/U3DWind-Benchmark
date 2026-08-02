"""B4f: Informed RRT* biased toward low-wind-magnitude corridors."""
from __future__ import annotations

from pathlib import Path

from ._common import finalise
from .b4e_rrtstar import _rrt_star


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("informed_rrtstar", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_rrt_star,
                    extra_plan_kwargs={"n_samples": int(cfg.get("n_samples", 5000)),
                                       "step": float(cfg.get("step", 60.0)),
                                       "goal_bias": float(cfg.get("goal_bias", 0.15)),
                                       "informed": True,
                                       "seed": int(seed)})
