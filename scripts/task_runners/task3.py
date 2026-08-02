"""Task 3 driver: sparse-sensor to dense-field wind reconstruction.

This track was numbered 5 in an earlier draft, so its modules and payloads keep
the legacy names (``Task5Dataset``, ``load_task5``, ``task5_manifest.json``);
only the paper-facing numbering is Task 3. Task 5 is noise propagation.

Every entry in BASELINE_REGISTRY points to a module that exposes
``train_and_evaluate(cfg, split, held_out_city, seed, out_dir) -> dict``.

Observation-noise sweep (T3-06). The main table runs at the configs' own
``obs_noise_sigma``; the sweep runs the same 14 configs again at each level of
``OBS_NOISE_SWEEP_MPS`` through the single ``obs_noise`` argument
(``scripts/run_benchmark.py --obs-noise``), so no config is hand-edited and no
config is duplicated per noise level. The override is recorded in the run's
``summary.json`` under ``obs_noise_override`` and reaches the pool provenance
as ``sensor_pool.obs_noise_sigma_mps``.
"""
from __future__ import annotations
from pathlib import Path
import sys

import yaml

_CODE_DIR = Path(__file__).resolve().parents[2]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from data.task3_sensors import (                                   # noqa: E402
    DEFAULT_SIGMA_OBS, OBS_NOISE_REF_SPEED_MPS, OBS_NOISE_SWEEP_MPS,
)


BASELINE_REGISTRY = {
    # Classical spatial interpolation
    "idw":                 "models.task3_sensors.b5a_idw",
    "voronoi":             "models.task3_sensors.b5b_voronoi",
    "rbf":                 "models.task3_sensors.b5c_rbf",
    "rbf_tps":             "models.task3_sensors.b5c_rbf",
    "kriging":             "models.task3_sensors.b5d_kriging",
    # ROM + data-assimilation
    "gappy_pod":           "models.task3_sensors.b5e_gappy_pod",
    "kalman":              "models.task3_sensors.b5f_kalman",
    "kalman_pod":          "models.task3_sensors.b5f_kalman",
    # Deep learning reconstruction
    "voronoi_cnn":         "models.task3_sensors.b5g_voronoi_cnn",
    "masked_unet":         "models.task3_sensors.b5h_masked_unet",
    "fno_sensor":          "models.task3_sensors.b5i_fno_sensor",
    "sensor_transformer":  "models.task3_sensors.b5j_sensor_transformer",
    "gat":                 "models.task3_sensors.b5k_gat",
    # Physics + generative
    "pi_reconstruct":      "models.task3_sensors.b5l_pi_reconstruct",
    "cond_diffusion":      "models.task3_sensors.b5m_cond_diffusion",
    "normalising_flow":    "models.task3_sensors.b5n_normalising_flow",
    "normalizing_flow":    "models.task3_sensors.b5n_normalising_flow",
}


def apply_obs_noise_override(cfg: dict, sigma_obs: float) -> dict:
    """Point one config at a different observation-noise level.

    Returns the record that goes into ``summary.json``. Two keys carry a
    sigma: ``obs_noise_sigma`` is what the generator adds to the sensor
    readings, ``sigma_obs`` is what the Kalman likelihood assumes. They are the
    same number unless a config deliberately declares a mismatch (a
    sensitivity run), so the override follows the likelihood only when the two
    agreed to begin with, and says which of the two happened.
    """
    sigma = float(sigma_obs)
    if sigma < 0.0:
        raise ValueError(f"--obs-noise must be >= 0, got {sigma}")
    prev = float(cfg.get("obs_noise_sigma", DEFAULT_SIGMA_OBS))
    cfg["obs_noise_sigma"] = sigma
    rec = {
        "obs_noise_sigma_mps": sigma,
        "config_obs_noise_sigma_mps": prev,
        "pct_of_reference_speed": round(sigma / OBS_NOISE_REF_SPEED_MPS, 6),
        "reference_speed_mps": OBS_NOISE_REF_SPEED_MPS,
        "sweep_grid_mps": list(OBS_NOISE_SWEEP_MPS),
        "on_sweep_grid": any(abs(sigma - s) <= 1e-9 for s in OBS_NOISE_SWEEP_MPS),
    }
    if "sigma_obs" in cfg:
        if abs(float(cfg["sigma_obs"]) - prev) <= 1e-12:
            cfg["sigma_obs"] = sigma
            rec["likelihood_sigma_followed"] = True
        else:
            rec["likelihood_sigma_followed"] = False
            rec["likelihood_sigma_mps"] = float(cfg["sigma_obs"])
    return rec


def run(cfg_path: Path, split: str, held_out_city: str, seed: int,
        out_dir: Path, dry_run: bool = False,
        obs_noise: float | None = None) -> dict:
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    name = cfg["name"]
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown Task 3 baseline '{name}'. "
                       f"Known: {sorted(BASELINE_REGISTRY)}")
    module_path = BASELINE_REGISTRY[name]
    override = None if obs_noise is None else \
        apply_obs_noise_override(cfg, obs_noise)
    if dry_run:
        return {"dry_run": True, "module": module_path, "cfg": cfg,
                "split": split, "seed": seed, "obs_noise_override": override}
    from importlib import import_module
    mod = import_module(module_path)
    out = mod.train_and_evaluate(cfg=cfg, split=split,
                                 held_out_city=held_out_city,
                                 seed=seed, out_dir=out_dir)
    if override is not None and isinstance(out, dict):
        # The baseline has already written summary.json; rewrite it so the
        # noise level a run was swept at travels with the run rather than only
        # with the shell command that launched it.
        from models.task3_sensors._common import save_summary
        out["obs_noise_override"] = override
        save_summary(Path(out_dir), out)
    return out
