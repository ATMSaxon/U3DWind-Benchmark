"""b5a: ISO 9613-1 still-air free field with multi-band absorption.

Reference: paper Sec 4.5 row 1. Per-receiver SPL is geometric spreading plus
ISO 9613-1 atmospheric absorption summed across nine third-octave bands, with
the same cardioid directivity the reference solver uses. No wind, no buildings:
a smooth radial pattern centred on the source, so it bounds how much of the
footprint structure is building-driven. The ``delta`` map is identically zero
by definition.

The prediction is recomputed here from (fluid shape, src_xy, src_z, rec_z); it
does not read the reference solver's ``freefield_dba`` array, so the row is a
prediction and not a slice of the label.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from data.task5_acoustic import (
    a_weighted_spl, DEFAULT_LW_DBA, DEFAULT_SRC_Z_RR, DEFAULT_REC_Z_RR,
)
from models.task5_noise._common import (
    load_task5, evaluate_on_split, save_summary, free_field_band,
)


def predict_one(sample: dict, lw_dba: float = DEFAULT_LW_DBA,
                 src_z_m: float = DEFAULT_SRC_Z_RR,
                 rec_z_m: float = DEFAULT_REC_Z_RR
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Free-field dB(A), zero wind delta, and the per-band stack.

    Heights are taken from the sample when present, so the baseline lives in the
    same re-referenced frame (LES floor = acoustic ground) as the diffraction
    reference; ``src_z_m``/``rec_z_m`` are only a fallback for older payloads.
    """
    spl_band = free_field_band(sample, src_z_m=src_z_m, lw_dba=lw_dba,
                               rec_z_m=rec_z_m)
    spl_dba = a_weighted_spl(spl_band, axis=0).astype(np.float32)
    delta = np.zeros_like(spl_dba)
    return spl_dba, delta, spl_band.astype(np.float32)


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    lw_dba = float(cfg.get("lw_dba", DEFAULT_LW_DBA))
    src_z_m = float(cfg.get("src_z_m", DEFAULT_SRC_Z_RR))
    rec_z_m = float(cfg.get("rec_z_m", DEFAULT_REC_Z_RR))

    def _pred(sample):
        spl, delta, _ = predict_one(sample, lw_dba=lw_dba, src_z_m=src_z_m,
                                     rec_z_m=rec_z_m)
        return spl, delta

    summary = evaluate_on_split(ds, sp["test"], _pred)
    summary.update({
        "baseline": "iso9613", "wind_aware": False, "is_reference": False,
        # The diffraction-shadow columns are 0 by construction for a model whose
        # prediction IS the free field: it can never place a shadow. Tables
        # should print them as "- (by construction)" rather than as a score.
        "shadow_by_construction": True,
    })
    save_summary(Path(out_dir), summary)
    return summary
