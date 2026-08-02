#!/usr/bin/env bash
# RETIRED: pre-redesign Task 5 finisher.
#
# This driver called scripts/parallel_analytic.py for the analytic rows and then
# trained the five neural baselines. Both halves are wrong now:
#   - parallel_analytic.py wrote a circular ref_ray row (0 dB error, IoU 1) into
#     runs/task5/ref_ray/IE/seed0/summary.json, the same file the corrected b5h
#     row writes, so whichever ran last won.
#   - the whole run used the pre-redesign frame (src_z = 100 m on the uncropped
#     volume, no receiver plane, binary line-of-sight occlusion) instead of the
#     re-referenced diffraction frame (ground_idx = 2, src_z = 120 m,
#     rec_z = 40 m, Maekawa building diffraction).
#
# Use scripts/finish_task5_diff.sh: it precomputes the diffraction ground truth
# and scores all eight baselines through scripts/run_benchmark.py.
set -u
echo "scripts/finish_task5.sh is retired; run scripts/finish_task5_diff.sh instead." >&2
exit 2
