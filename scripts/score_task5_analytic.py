"""RETIRED: the legacy low-memory scorer for the analytic Task 5 baselines.

Same tombstone as ``scripts/parallel_analytic.py`` and for the same reason: it
wrote ``runs/task5/<name>/IE/seed0/summary.json`` from a ref_ray "prediction"
that was literally the ground-truth array (``pred_wind = gt_wind``) timed at
0.0 s, so the reference row scored 0 dB error, IoU 1 and zero cost by
construction. It also evaluated at ``SRC_Z = 100`` m on the uncropped volume
with no receiver plane, which is not the frame the diffraction redesign locked
in (ground_idx = 2, src_z = 120 m, rec_z = 40 m above the fluid floor).

Use ``scripts/finish_task5_diff.sh``, which drives all eight baselines through
``scripts/run_benchmark.py``. The reference row is now
``models/task5_noise/b5h_ref_ray.py``: NaN error columns, ``is_reference:
true``, and an honest ``label_gen_time_mean_s``.
"""
from __future__ import annotations

REPLACEMENT = "scripts/finish_task5_diff.sh"

MESSAGE = (
    "scripts/score_task5_analytic.py is retired and refuses to run.\n"
    "Its ref_ray row was the ground truth scored against itself (0 dB error,\n"
    "IoU 1, 0.0 s) and its frame predates the diffraction redesign.\n"
    f"Run {REPLACEMENT} instead."
)


def main() -> None:
    raise SystemExit(MESSAGE)


if __name__ == "__main__":
    main()
