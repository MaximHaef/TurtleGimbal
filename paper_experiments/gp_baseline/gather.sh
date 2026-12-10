#!/bin/bash
# Copy the small result files of this experiment into raw/ (runs/ is not in Git). Per-origin npz files stay in runs/.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); OUT=$(cd "$(dirname "$0")" && pwd)/raw
cd "$ROOT"
mkdir -p $OUT
G=runs/gp_baseline/all
cp $G/summary.json $G/summary.log $OUT/                   # eval_gp.py summary: RMSE, CRPS, coverage, bootstrap intervals
cp $G/hp.json $G/cmd_gp.json $G/hewing_hp.json $OUT/      # fitted hyperparameters (Matern, command GP, Hewing)
for r in gimbal_floor_s4 chopsticks_random_s4; do         # s4 tuning (never s5)
  cp $G/tune_$r.json $G/emp_tune_$r.json $G/cmd_tune_$r.json $G/hewing_tune_$r.json $OUT/
done
cp $G/run.log $G/cmd.log $G/hewing_fit.log $G/hewing_tune.log $G/hewing_eval.log $OUT/
echo "copied to $OUT"
