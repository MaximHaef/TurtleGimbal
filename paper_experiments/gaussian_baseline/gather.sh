#!/bin/bash
# Copy the result files this experiment uses into raw/ (runs/ is not in Git).
# Run from anywhere on the machine that holds runs/; collect.py then needs only raw/.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); OUT=$(cd "$(dirname "$0")" && pwd)/raw
cd "$ROOT"
mkdir -p $OUT
G=runs/gaussian_baseline
cp $G/summary.json $OUT/                                  # summarize.py: RMSE, CRPS, coverage, bootstrap intervals
for r in gimbal_floor_s4 chopsticks_random_s4; do
  cp $G/tune_$r.json $OUT/                                # eval_conditioning.py tune: s4 objective over the grids
done
cp $G/check.txt $OUT/check_stride10.txt                   # eval_conditioning.py check (harness vs model_comparison)
for r in 4 8; do
  cp runs/gauss_r${r}_all/log.csv $OUT/gauss_r${r}_all_log.csv   # train_gaussian.py
  cp runs/gauss_r${r}_all.log $OUT/gauss_r${r}_all_train.txt
done
echo "copied to $OUT"
