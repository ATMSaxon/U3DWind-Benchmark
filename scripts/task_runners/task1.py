"""Task 1 driver: wind-field surrogate training/evaluation.

Loads a YAML config, dispatches to the named baseline, trains/evaluates with
seed control, writes metrics.json. Wiring to real baselines is a TBD until
the Shanghai data is inspected and canonical field shapes confirmed.
"""
from __future__ import annotations

from pathlib import Path
import yaml


BASELINE_REGISTRY = {
    "log_law":        "models.task1_surrogate.b1a_loglaw",
    "loglaw":         "models.task1_surrogate.b1a_loglaw",
    "kriging":        "models.task1_surrogate.b1b_kriging",
    "xgboost":        "models.task1_surrogate.b1c_xgboost",
    "cnn3d":          "models.task1_surrogate.b1d_cnn3d",
    "unet3d":         "models.task1_surrogate.b1e_unet3d",
    "resunet3d":      "models.task1_surrogate.b1f_resunet3d",
    "resunet":        "models.task1_surrogate.b1f_resunet3d",
    "attunet":        "models.task1_surrogate.b1g_attunet",
    "fno3d":          "models.task1_surrogate.b1h_fno3d",
    "deeponet":       "models.task1_surrogate.b1i_deeponet",
    "gino":           "models.task1_surrogate.b1j_gino",
    "swin3d":         "models.task1_surrogate.b1k_swin3d",
    "pinnunet":       "models.task1_surrogate.b1l_pinnunet",
    "diffusion":      "models.task1_surrogate.b1m_diffusion",
    "multifidelity":  "models.task1_surrogate.b1n_multifidelity",
    # --- Uncertainty-quantification variants
    "unet3d_ensemble":   "models.task1_surrogate.b1e_unet3d_ensemble",
    "unet3d_mcdropout":  "models.task1_surrogate.b1e_unet3d_mcdropout",
    "fno3d_ensemble":    "models.task1_surrogate.b1h_fno3d_ensemble",
    "swin3d_conformal":  "models.task1_surrogate.b1k_swin3d_conformal",
}


def run(cfg_path: Path, split: str, held_out_city: str, seed: int,
        out_dir: Path, dry_run: bool = False) -> dict:
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    module_path = BASELINE_REGISTRY[name]
    if dry_run:
        return {"dry_run": True, "module": module_path, "cfg": cfg, "split": split, "seed": seed}
    from importlib import import_module
    mod = import_module(module_path)
    return mod.train_and_evaluate(cfg=cfg, split=split, held_out_city=held_out_city,
                                  seed=seed, out_dir=out_dir)
