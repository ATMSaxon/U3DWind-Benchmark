"""b5b: Still-air ray tracer with binary line-of-sight occlusion.

Reference: paper Sec 4.5 row 2. Same free field as b5a (ISO 9613 spreading +
absorption + cardioid) plus two terms it computes itself:

    - 3D Bresenham line-of-sight check from the source voxel to each receiver
      voxel on the ``rec_z`` plane; blocked receivers take a flat
      -OCCLUSION_PENALTY_DB attenuation.
    - Partial recovery via first-order specular reflection off building
      facades, modulated by ``BUILDING_ABSORPTION``.

This is deliberately the *pre-redesign* occlusion model: a binary insertion
loss, not the reference's graded Maekawa field. It is the baseline that shows
what a binary occlusion model misses, so it must run its own line-of-sight
sweep rather than read the reference's cached ``spl_still`` array. No wind:
``delta`` is identically zero.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from data.task5_acoustic import (
    a_weighted_spl, line_of_sight_blocked, first_order_reflection_gain_db,
    OCCLUSION_PENALTY_DB, DEFAULT_LW_DBA, DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR,
)
from models.task5_noise._common import (
    load_task5, evaluate_on_split, save_summary, free_field_band,
    sample_geometry,
)

# Line-of-sight sweep granularity: one Bresenham ray per LOS_STEP_M tile, with
# the result painted over that tile. 8 m is the submitted setting and stays the
# default, because coarsening it to 64 m silently changes what this row is: a
# 64 m sweep casts ~64x fewer rays and resolves the shadow on 64 m tiles, i.e.
# a blockier shadow than the one the paper reported, which is not comparable to
# the submitted number even though the column header is the same.
#
# The cost is real and is paid inside the timed prediction path: the sweep is
# O((Y/step) * (X/step)) Bresenham traces, so 8 m is ~64x the 64 m cost and is
# the dominant term in this baseline's inference_time_mean_s. That is the
# honest trade a binary-occlusion model makes, so it belongs in the timing
# column rather than being hidden by a coarser grid. ``los_step_m`` in the
# config overrides it and is stamped into the summary either way.
LOS_STEP_M = 8.0


def predict_one(sample: dict, lw_dba: float = DEFAULT_LW_DBA,
                 src_z_m: float = DEFAULT_SRC_Z_RR,
                 rec_z_m: float = DEFAULT_REC_Z_RR,
                 los_step_m: float = LOS_STEP_M
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fluid = np.asarray(sample["fluid"], dtype=np.float32)
    Z = fluid.shape[0]
    Y, X, dx, sx, sy, sz, rz = sample_geometry(sample, src_z_m, rec_z_m)
    dz = float(sample["dz"])
    spl_band = free_field_band(sample, src_z_m=src_z_m, lw_dba=lw_dba,
                               rec_z_m=rec_z_m)

    # 3D LOS occlusion via subsampled Bresenham. The sample's fluid mask is
    # already re-referenced so z index 0 is the acoustic ground, hence both the
    # source and the receiver plane index straight off sz / rz.
    z_idx_src = max(0, min(Z - 1, int(round(sz / max(dz, 1e-3)))))
    z_idx_rec = max(0, min(Z - 1, int(round(rz / max(dz, 1e-3)))))
    sx_idx = max(0, min(X - 1, int(round(sx / max(dx, 1e-3)))))
    sy_idx = max(0, min(Y - 1, int(round(sy / max(dx, 1e-3)))))
    step = max(1, int(round(los_step_m / dx)))
    occ_loss = np.zeros((Y, X), dtype=np.float32)
    for ry in range(0, Y, step):
        for rx in range(0, X, step):
            blocked = line_of_sight_blocked(
                fluid, (sx_idx, sy_idx, z_idx_src), (rx, ry, z_idx_rec))
            if blocked:
                pen = OCCLUSION_PENALTY_DB - first_order_reflection_gain_db(
                    fluid, (sx_idx, sy_idx, z_idx_src), (rx, ry, z_idx_rec), True)
                y0, y1 = ry, min(Y, ry + step)
                x0, x1 = rx, min(X, rx + step)
                occ_loss[y0:y1, x0:x1] = -pen
    spl_band = spl_band + occ_loss[None]
    spl_dba = a_weighted_spl(spl_band, axis=0).astype(np.float32)
    delta = np.zeros_like(spl_dba)
    return spl_dba, delta, spl_band.astype(np.float32)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    lw_dba = float(cfg.get("lw_dba", DEFAULT_LW_DBA))
    src_z_m = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    rec_z_m = float(cfg.get("rec_z_m", DEFAULT_REC_Z_RR))
    los_step_m = float(cfg.get("los_step_m", LOS_STEP_M))

    def _pred(sample):
        spl, delta, _ = predict_one(sample, lw_dba=lw_dba, src_z_m=src_z_m,
                                     rec_z_m=rec_z_m, los_step_m=los_step_m)
        return spl, delta

    summary = evaluate_on_split(ds, sp["test"], _pred)
    summary.update({"baseline": "still_ray", "wind_aware": False,
                     "is_reference": False, "los_step_m": los_step_m})
    save_summary(Path(out_dir), summary)
    return summary
