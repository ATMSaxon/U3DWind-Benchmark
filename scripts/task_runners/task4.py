"""Task 4 driver: vertiport site comparison and ranking.

Every entry in BASELINE_REGISTRY points to a module that exposes
``train_and_evaluate(cfg, split, held_out_city, seed, out_dir) -> dict``.
"""
from __future__ import annotations
from pathlib import Path
import yaml


BASELINE_REGISTRY = {
    # Standards-based rules
    "lawson":             "models.task4_vertiport.b3a_lawson",
    "nen8100":            "models.task4_vertiport.b3b_nen8100",
    "aij":                "models.task4_vertiport.b3c_aij",
    "windrose_avg":       "models.task4_vertiport.b3d_windrose_avg",
    "iec_availability":   "models.task4_vertiport.b3e_iec_availability",
    # Multi-criteria decision analysis (pymcdm)
    "ahp":                "models.task4_vertiport.b3f_ahp",
    "topsis":             "models.task4_vertiport.b3g_topsis",
    "promethee":          "models.task4_vertiport.b3h_promethee",
    "vikor":              "models.task4_vertiport.b3i_vikor",
    # Learning-to-rank
    "ranknet":            "models.task4_vertiport.b3j_ranknet",
    "lambdamart":         "models.task4_vertiport.b3k_lambdamart",
    "listnet":            "models.task4_vertiport.b3l_listnet",
    "listmle":            "models.task4_vertiport.b3m_listmle",
    # Set-based deep learning
    "deepsets":           "models.task4_vertiport.b3n_deepsets",
    "set_transformer":    "models.task4_vertiport.b3o_set_transformer",
    "gat_ranker":         "models.task4_vertiport.b3p_gat_ranker",
    # Optimisation + UQ
    "milp":               "models.task4_vertiport.b3v_milp",
    "ensemble_borda":     "models.task4_vertiport.b3u1_ensemble_borda",
    "bayesian_listmle":   "models.task4_vertiport.b3u2_bayesian_listmle",
    "conformal_ranking":  "models.task4_vertiport.b3u3_conformal_ranking",
    # Circularity audit row (not a competitor): how much of the label a
    # linear map of the four exposed features recovers.
    "linear_probe":       "models.task4_vertiport.b3w_linear_probe",
}


def run(cfg_path: Path, split: str, held_out_city: str, seed: int,
        out_dir: Path, dry_run: bool = False) -> dict:
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown Task 4 baseline '{name}'. "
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
