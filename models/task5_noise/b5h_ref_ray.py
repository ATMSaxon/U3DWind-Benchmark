"""b5h: Reference diffraction + PE solver (the label itself).

Reference: paper Sec 4.5 last row. This is not a baseline: it IS the synthetic
ground truth the other rows are scored against, produced by
``data.task5_acoustic.reference_diffraction_spl``. Scoring it against itself
returns 0 dB error and IoU 1 by construction, which is not a result, so the
error columns are emitted as NaN and the row carries ``is_reference: true`` so
tables can separate it from the scored block.

What this row does contribute is the honest wallclock cost of producing one
reference footprint, reported as ``label_gen_time_mean_s``. That is the
numerator of any speedup claim; the denominator must be another row's
``inference_time_mean_s``, which now covers that row's whole prediction path.
The per-stage split (diffraction solve vs PE march) is recorded too, because
the surrogate replaces only the PE part.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from data.task5_acoustic import (
    reference_diffraction_spl, DEFAULT_LW_DBA,
)
from models.task5_noise._common import (
    load_task5, save_summary, label_provenance,
)

NAN = float("nan")


def train_and_evaluate(cfg: dict, split: str, held_out_city: str,
                        seed: int, out_dir: Path) -> dict:
    ds, sp = load_task5(cfg, split, held_out_city, seed)
    lw_dba = float(cfg.get("lw_dba", DEFAULT_LW_DBA))
    # Time the solver on a handful of test samples. The dataset already
    # re-referenced field/fluid to the acoustic ground, so ground_idx=0 here.
    n_time = int(cfg.get("n_time_samples", 6))
    n_time = min(n_time, len(sp["test"]))
    times_full, times_nowind = [], []
    for i in sp["test"][:n_time]:
        sample = ds[i]
        kw = dict(
            field=np.asarray(sample["field"]),
            fluid=np.asarray(sample["fluid"]),
            dx_m=float(sample["dx"]), dz_m=float(sample["dz"]),
            src_xy_m=(float(sample["src_xy"][0]), float(sample["src_xy"][1])),
            src_z_m=float(sample["src_z"]), rec_z_m=float(sample["rec_z"]),
            ground_idx=0, lw_dba=lw_dba,
        )
        t0 = time.perf_counter()
        reference_diffraction_spl(add_wind=True, **kw)
        times_full.append(time.perf_counter() - t0)
        # Same solve without the PE march: the difference is the cost of the
        # wind term, which is what a wind surrogate actually replaces.
        t0 = time.perf_counter()
        reference_diffraction_spl(add_wind=False, **kw)
        times_nowind.append(time.perf_counter() - t0)

    summary = {
        # Self-scoring is meaningless; emit NaN so no table prints 0 / 1.0 as
        # if it were a result.
        "spl_l2_db_mean": NAN,
        "max_spl_deviation_db_mean": NAN,
        "wind_rmse_db_mean": NAN,
        "shadow_iou_mean": NAN,
        "shadow_boundary_dist_m_mean": NAN,
        "wind_dir_mean": NAN,
        "n_test": int(len(sp["test"])),
        "baseline": "ref_ray",
        "wind_aware": True,
        "is_reference": True,
        "scored": False,
        "note": ("Reference decomposition, not a prediction: this row IS the "
                  "label. Error and discrimination columns are undefined; only "
                  "the label-generation wallclock is meaningful."),
    }
    # This row defines the label, so its own limits travel with it.
    summary.update(label_provenance())
    if times_full:
        summary["label_gen_time_mean_s"] = float(np.mean(times_full))
        summary["label_gen_time_std_s"] = float(np.std(times_full))
        summary["label_gen_n_solved"] = int(len(times_full))
    if times_nowind:
        summary["label_gen_time_no_wind_mean_s"] = float(np.mean(times_nowind))
        summary["label_gen_pe_time_mean_s"] = float(
            np.mean(times_full) - np.mean(times_nowind))
    save_summary(Path(out_dir), summary)
    return summary
