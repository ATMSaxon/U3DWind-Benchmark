"""B4c: A* with wind-aware edge energies (along-track wind effect)."""
from __future__ import annotations

from pathlib import Path

from ._common import finalise
from .b4b_astar import _astar


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                       seed: int, out_dir: Path) -> dict:
    return finalise("astar_wind", cfg, split, held_out_city, seed, out_dir,
                    plan_fn=_astar,
                    extra_plan_kwargs={
                        "wind_aware": True,
                        "coarsen_xy": int(cfg.get("coarsen_xy", 4)),
                        "coarsen_z": int(cfg.get("coarsen_z", 1)),
                    })
