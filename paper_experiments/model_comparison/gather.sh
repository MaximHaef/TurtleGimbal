#!/bin/bash
# Copy the result files this comparison uses into raw/ (runs/ is not in Git).
# Run from anywhere on the machine that holds runs/; collect.py then needs only raw/.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); OUT=$(cd "$(dirname "$0")" && pwd)/raw
cd "$ROOT"
mkdir -p $OUT/replay $OUT/eval $OUT/bench_pi

rep() {  # runs/<src> without extension -> raw/replay/<dst>.{json,txt} (txt has the effective sample size)
  cp runs/$1.json $OUT/replay/$2.json
  cp runs/$1.txt  $OUT/replay/$2.txt
}

for r in gimbal_floor_s5 chopsticks_random_s5; do
  # replay_weighting.py on s5 with p0, p1 tuned on s4 ("val"); the top-level replay_*_s5 of unet_m_all were tuned on s5, not used
  rep unet_m_all/is_ablation/${r}_val unet_m_all_M8_$r
  cp runs/unet_m_all/eval_$r.txt $OUT/eval/unet_m_all_M8_$r.txt
  for M in 16 32; do
    rep unet_m_all/m$M/${r}_val unet_m_all_M${M}_$r
    cp runs/unet_m_all/m$M/eval_$r.txt $OUT/eval/unet_m_all_M${M}_$r.txt
  done
  for M in 8 16 32; do
    rep unet_s_all/m$M/${r}_val unet_s_all_M${M}_$r
    cp runs/unet_s_all/m$M/eval_$r.txt $OUT/eval/unet_s_all_M${M}_$r.txt
  done
  # ablation of the eq. 8 weighting: p0 = p1 = 0 (gyro noise only), U-Net M at M = 8 and 32
  rep unet_m_all/is_ablation/${r}_gyro unet_m_all_M8_${r}_gyro
  rep unet_m_all/m32/${r}_gyro         unet_m_all_M32_${r}_gyro
  # large MSE U-Net (unet_mse architecture, all data; runs/train_unet_mse_all.sh): only its det and physical rows are used
  rep unet_mse_all/replay_$r unet_mse_all_$r
  cp runs/unet_mse_all/eval_$r.txt $OUT/eval/unet_mse_all_$r.txt
  # LSTM of Lu et al. (tools/flow_predictor/lstm.py, gain auto; runs/train_lstm_all.sh, runs/replay_lstm_all.sh): det row only
  rep lstm_all/replay_$r lstm_all_$r
  cp runs/lstm_all/eval_$r.txt $OUT/eval/lstm_all_$r.txt
done
# stride-1 evaluation of the LSTM and U-Net S in the ../gaussian_baseline harness (eval_stride1.py)
mkdir -p $OUT/stride1
cp runs/model_comparison_s1/summary.json runs/model_comparison_s1/tune_*.json $OUT/stride1/
cp bags/predictor_test_20261205/bench_all.csv bags/predictor_test_20261205/bench_cores.csv $OUT/bench_pi/
echo "copied to $OUT"
