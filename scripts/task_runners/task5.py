"""Task 5 driver: UAV noise propagation under wind.

Eight baselines mirror paper Sec 4.5 (still-air free / still-air ray /
wind-blind UNet / wind-blind MLP / wind-aware UNet / wind-aware FNO /
wind-aware ray surrogate / reference wind-aware ray tracer).
"""
from __future__ import annotations
from pathlib import Path
import yaml


BASELINE_REGISTRY = {
    "iso9613":         "models.task5_noise.b5a_iso9613",
    "still_ray":       "models.task5_noise.b5b_still_ray",
    "unet2d_blind":    "models.task5_noise.b5c_unet2d_blind",
    "mlp_blind":       "models.task5_noise.b5d_mlp_blind",
    "unet3d_aware":    "models.task5_noise.b5e_unet3d_aware",
    "fno_aware":       "models.task5_noise.b5f_fno_aware",
    "ray_surrogate":   "models.task5_noise.b5g_ray_surrogate",
    "ref_ray":         "models.task5_noise.b5h_ref_ray",
}


def run(cfg_path: Path, split: str, held_out_city: str, seed: int,
        out_dir: Path, dry_run: bool = False) -> dict:
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown Task 5 baseline '{name}'. "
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
