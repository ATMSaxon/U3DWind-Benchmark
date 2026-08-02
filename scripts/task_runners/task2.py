"""Task 2 driver: trajectory risk assessment + auxiliary path planners.

Task 2 has two subtask families:

    - **Risk scorers** (``models.task2_risk.b2*``): consume a 4D trajectory
      and the wind environment, emit a calibrated risk probability R in [0, 1].
    - **Path planners** (``models.task2_planners.b4*``): generate candidate
      3D trajectories between an origin-destination pair under the resolved
      wind field; their outputs are evaluated by the risk scorers above.

Both families dispatch through this driver via a unified ``BASELINE_REGISTRY``;
each entry points to a module that exposes ``train_and_evaluate(cfg, split,
held_out_city, seed, out_dir) -> dict``.
"""
from __future__ import annotations
from pathlib import Path
import yaml

from task_runners.task2_planners import BASELINE_REGISTRY as PLANNER_REGISTRY


RISK_REGISTRY = {
    # Rule-based
    "gust_exceedance":   "models.task2_risk.b2a_gust_exceedance",
    "shear_integral":    "models.task2_risk.b2b_shear_integral",
    "richardson":        "models.task2_risk.b2c_richardson",
    "aij_adapted":       "models.task2_risk.b2d_aij_adapted",
    "control_effort":    "models.task2_risk.b2e_control_effort",
    # Reference row for the regression columns (T2-09): predicts the train-mean
    # risk, so MAE has a floor the table can be read against.
    "constant_risk":     "models.task2_risk.b2w_constant_risk",
    # Classical ML
    "random_forest":     "models.task2_risk.b2f_random_forest",
    "xgboost":           "models.task2_risk.b2g_xgboost",
    "gp_classifier":     "models.task2_risk.b2h_gp_classifier",
    # Sequence DL
    "cnn1d":             "models.task2_risk.b2i_cnn1d",
    "bilstm":            "models.task2_risk.b2j_bilstm",
    "transformer":       "models.task2_risk.b2k_transformer",
    "graphsage":         "models.task2_risk.b2l_graphsage",
    # Hybrid / physics-informed
    "pi_transformer":    "models.task2_risk.b2m_pi_transformer",
    "field_conditioned": "models.task2_risk.b2n_field_conditioned",
    # UQ / statistical
    "gev":               "models.task2_risk.b2v_gev",
    # --- Uncertainty-quantification variants
    "transformer_ensemble":              "models.task2_risk.b2u1_ensemble",
    "transformer_mcdropout":             "models.task2_risk.b2u2_mcdropout",
    "field_conditioned_heteroscedastic": "models.task2_risk.b2u3_heteroscedastic",
    "xgboost_conformal":                 "models.task2_risk.b2u4_conformal",
}

# Unified registry: risk scorers + path planners (planners merged under T2)
BASELINE_REGISTRY = {**RISK_REGISTRY, **PLANNER_REGISTRY}


def run(cfg_path: Path, split: str, held_out_city: str, seed: int,
        out_dir: Path, dry_run: bool = False) -> dict:
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown Task 2 baseline '{name}'. "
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
