"""RETIRED: the legacy parallel re-score of the analytic Task 5 baselines.

This script used to fan the iso9613 / still_ray / ref_ray evaluations across
processes and write ``runs/task5/<name>/IE/seed0/summary.json`` directly. It is
kept as a tombstone rather than deleted because that output path is the same one
the current baselines write, so a stale copy of this file left on a server could
silently overwrite the corrected rows with the ones it used to produce.

Three reasons it may not run any more:

  1. The ref_ray row it wrote was circular. It emitted
     ``spl_l2_db_mean = 0``, ``max_spl_deviation_db_mean = 0`` and
     ``shadow_iou_mean = 1`` as if they were scores, when they are identities:
     the reference solver IS the label. The corrected row
     (``models/task5_noise/b5h_ref_ray.py``) emits NaN for every error column,
     carries ``is_reference: true``, and reports its wallclock under
     ``label_gen_time_mean_s`` so no speedup can be formed from two
     incomparable timers.
  2. It evaluated in the pre-redesign frame: source at 100 m on the raw
     (uncropped) volume, no receiver plane, and the retired
     ``reference_wind_aware_spl`` binary-occlusion solver. The current frame is
     ``ground_idx = 2`` (the LBM-LES fluid floor is the acoustic ground),
     ``src_z = 120 m`` and ``rec_z = 40 m`` above that floor, with Maekawa
     building diffraction as the primary term.
  3. It aggregated without the free-field map, so it could only produce the
     legacy wind-delta shadow IoU, not the building-diffraction shadow columns
     the table now reports.

Use ``scripts/finish_task5_diff.sh`` instead. It precomputes the diffraction
ground truth and then runs all eight baselines through
``scripts/run_benchmark.py``, which is the single scoring path: every row is
produced by ``models/task5_noise/_common.evaluate_on_split`` from that
baseline's own predictor, so the analytic and neural rows are comparable by
construction.
"""
from __future__ import annotations

import sys

REPLACEMENT = "scripts/finish_task5_diff.sh"

MESSAGE = (
    "scripts/parallel_analytic.py is retired and refuses to run.\n"
    "It writes runs/task5/<name>/IE/seed0/summary.json, the same path the\n"
    "corrected baselines write, but it produces a circular ref_ray row\n"
    "(0 / 0 / 1 by identity) in the pre-redesign frame (src_z=100 m, no\n"
    "receiver plane, uncropped volume, retired reference_wind_aware_spl).\n"
    f"Run {REPLACEMENT} instead: it precomputes the diffraction ground truth\n"
    "and scores all eight baselines through scripts/run_benchmark.py, which is\n"
    "the only path that emits the is_reference / NaN / label_gen_time_mean_s\n"
    "row shape."
)


def main() -> None:
    raise SystemExit(MESSAGE)


if __name__ == "__main__":
    main()
