#!/usr/bin/env bash
# Launch the baseline sweep on 8 GPUs.
# Scheduled as screen/tmux sessions, one baseline per session, 8 in parallel.
set -euo pipefail

TASK1_MODELS=(loglaw kriging xgboost cnn3d unet3d resunet3d attunet fno3d deeponet gino swin3d pinnunet diffusion multifidelity)
TASK2_MODELS=(gust_exceedance shear_integral richardson aij_score control_effort random_forest xgboost gp_classifier cnn1d bilstm transformer graphsage pi_transformer field_conditioned gev)
# Task 3 is sparse-sensor reconstruction (configs/task3, models/task3_sensors).
TASK3_MODELS=(idw voronoi rbf kriging gappy_pod kalman voronoi_cnn masked_unet sensor_transformer fno_sensor gat pi_reconstruct cond_diffusion normalising_flow)
# Task 4 is vertiport siting. This list used to be queued as "--task 3", which
# run_benchmark.py routes to the sensor-reconstruction runner, so no local
# dispatch path ever produced a vertiport row; the UQ and circularity-audit
# baselines (ensemble_borda, bayesian_listmle, conformal_ranking, linear_probe)
# were missing from it as well.
TASK4_MODELS=(lawson nen8100 aij windrose_avg iec_availability ahp topsis promethee vikor ranknet lambdamart listnet listmle deepsets set_transformer gat_ranker milp ensemble_borda bayesian_listmle conformal_ranking linear_probe)

SEEDS=(0 1 2)
SPLITS=(ID IE CC)
# Task 4 has no IE column: its label belongs to a (city, inflow slot) group and
# is shared by the slot's 16 sibling directions, so a direction hold-out leaves
# every test query's answer vector in the training set. SO holds out whole
# slots instead (data/task4_dataset.py).
TASK4_SPLITS=(ID SO CC)
HELD_OUT_CITY=HongKong

queue_file=".runqueue"
: > "$queue_file"
for m in "${TASK1_MODELS[@]}"; do for s in "${SEEDS[@]}"; do for sp in "${SPLITS[@]}"; do
  echo "python scripts/run_benchmark.py --task 1 --model $m --split $sp --seed $s" >> "$queue_file"
done; done; done
for m in "${TASK2_MODELS[@]}"; do for s in "${SEEDS[@]}"; do for sp in "${SPLITS[@]}"; do
  echo "python scripts/run_benchmark.py --task 2 --model $m --split $sp --seed $s" >> "$queue_file"
done; done; done
for m in "${TASK3_MODELS[@]}"; do for s in "${SEEDS[@]}"; do for sp in "${SPLITS[@]}"; do
  echo "python scripts/run_benchmark.py --task 3 --model $m --split $sp --seed $s" >> "$queue_file"
done; done; done
for m in "${TASK4_MODELS[@]}"; do for s in "${SEEDS[@]}"; do for sp in "${TASK4_SPLITS[@]}"; do
  # CC names its held-out city on the command line; the other splits ignore it.
  if [ "$sp" = "CC" ]; then
    echo "python scripts/run_benchmark.py --task 4 --model $m --split $sp --seed $s --held-out-city $HELD_OUT_CITY" >> "$queue_file"
  else
    echo "python scripts/run_benchmark.py --task 4 --model $m --split $sp --seed $s" >> "$queue_file"
  fi
done; done; done

total=$(wc -l < "$queue_file")
echo "queued $total runs"

# Parallel dispatch, 8 GPUs, one slot per GPU
export CUDA_VISIBLE_DEVICES_LIST=(0 1 2 3 4 5 6 7)
parallel -j 8 --colsep ' ' --joblog logs/sweep.joblog --resume --resume-failed \
    'CUDA_VISIBLE_DEVICES={%.} {}' :::: "$queue_file"
