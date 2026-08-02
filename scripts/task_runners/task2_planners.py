"""Task 2 planner-track driver: wind-aware energy-optimal UAM trajectory
planning (supplementary table, per locked decision G15).

Every entry in BASELINE_REGISTRY points to a module that exposes
``train_and_evaluate(cfg, split, held_out_city, seed, out_dir) -> dict``.
"""
from __future__ import annotations
from pathlib import Path
import yaml


BASELINE_REGISTRY = {
    # Classical graph search
    "dijkstra":           "models.task2_planners.b4a_dijkstra",
    "astar":              "models.task2_planners.b4b_astar",
    "astar_wind":         "models.task2_planners.b4c_astar_wind",
    "dstar_lite":         "models.task2_planners.b4d_dstar_lite",
    # Sampling
    "rrtstar":            "models.task2_planners.b4e_rrtstar",
    "informed_rrtstar":   "models.task2_planners.b4f_informed_rrtstar",
    # Optimal control / programming
    "milp":               "models.task2_planners.b4g_milp",
    "dp":                 "models.task2_planners.b4h_dp",
    "ilqr":               "models.task2_planners.b4i_ilqr",
    "mpc":                "models.task2_planners.b4j_mpc",
    # Learned planners
    "bc":                 "models.task2_planners.b4k_bc",
    "ppo":                "models.task2_planners.b4l_ppo",
    "gnn_planner":        "models.task2_planners.b4m_gnn_planner",
    "traj_transformer":   "models.task2_planners.b4n_traj_transformer",
    # UQ / robust
    "chance_milp":        "models.task2_planners.b4u1_chance_milp",
    "risk_averse_mpc":    "models.task2_planners.b4u2_risk_averse_mpc",
    "worst_case_robust":  "models.task2_planners.b4u3_worst_case_robust",
}


def run(cfg_path: Path, split: str, held_out_city: str, seed: int,
        out_dir: Path, dry_run: bool = False) -> dict:
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown Task 2 planner baseline '{name}'. "
                       f"Known: {sorted(BASELINE_REGISTRY)}")
    module_path = BASELINE_REGISTRY[name]
    if dry_run:
        return {"dry_run": True, "module": module_path, "cfg": cfg,
                "split": split, "seed": seed}
    from importlib import import_module
    mod = import_module(module_path)
    return mod.train_and_evaluate(cfg=cfg, split=split,
                                  held_out_city=held_out_city,
                                  seed=seed, out_dir=out_dir)
