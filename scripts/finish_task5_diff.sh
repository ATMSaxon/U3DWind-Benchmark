#!/usr/bin/env bash
# Diffraction-redesign Task 5 re-run on Featurize (self-contained, nohup-safe).
#   1. recompute the building-diffraction + wind GT into the canonical GT cache
#   2. run all 8 baselines (each computes its own prediction; neural train on GPU)
set -u
cd /home/featurize/work/laat_task5/code
export PYTHONPATH=/home/featurize/work/laat_task5/code
M=/home/featurize/work/laat_task5/cache/task5/task5_manifest.json

# The GT cache directory is NOT hard-coded here. Both this precompute step and
# models.task5_noise._common.load_task5 resolve it through
# data.task5_dataset.resolve_gt_cache_dir: the single canonical config key
# `gt_cache_dir` when a config sets one, otherwise <manifest dir>/gt_cache_diff.
# That is what stops the baselines from reading the stale pre-redesign PE cache
# while this script fills a different directory.
echo "===== GT (diffraction + wind) $(date) ====="
python scripts/precompute_t5_gt.py --manifest "$M" --workers 16 \
    --n-src-x 4 --n-src-y 4 --src-z-m 120 --rec-z-m 40 --ground-idx 2 \
    || echo "!!! GT precompute failed"

echo "===== BASELINES $(date) ====="
for m in iso9613 still_ray ref_ray unet2d_blind mlp_blind ray_surrogate fno_aware unet3d_aware; do
  echo "----- $m $(date) -----"
  CUDA_VISIBLE_DEVICES=0 python scripts/run_benchmark.py --task 5 --model "$m" \
      --split IE --seed 0 --out runs 2>&1 || echo "!!! $m failed"
done

echo "===== FINISH_DIFF_DONE $(date) ====="
