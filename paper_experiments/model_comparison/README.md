# Model comparison: accuracy vs inference time on the Pi

**Question:** how much do the flow-matching residuals (eq. 7) with M candidates and the eq. 8 weighting gain over a deterministic (MSE) network, and what does each choice of network size and M cost on the gimbal Pi?

**Short answer:** at T_a = 50 ms and a 50 ms predictor period, every flow configuration beats the large MSE U-Net. Yaw RMSE is 10–13 % lower on the floor and 6–9 % lower on the chopsticks. With a 100 ms period the chopsticks gain shrinks to 2–3 %. The eq. 8 weighting adds 0–3 % on top of the plain mean of the candidates, but only when p0, p1 are tuned: with gyro noise alone (p0 = p1 = 0) it is 3–10 % worse than no weighting. Within the 70 ms Pi budget, U-Net S at M = 16 (29 ms) is within about 1 % of the best configuration that fits. The LSTM of Lu et al. (deterministic, 0.09 M) is as good as the large MSE U-Net (floor 7 % better, chopsticks 1 % worse) at a sixth of its Pi time (1.4 vs 8.5 ms), and also loses to every flow configuration.

![Yaw RMSE vs inference time on the Pi](fig_rmse_vs_pi_time.png)

*Yaw RMSE at t + T_a (T_a = 50 ms, predictor period 50 ms) on the two held-out test runs vs median inference time on the Raspberry Pi 4 (ONNX Runtime, 2 threads). Flow models: eq. 8 weighted mean of M candidates, N = 4 Euler steps. The physical model alone is at 111 (floor) and 141 mrad/s (chopsticks), off the chart. The y-axes do not start at 0.*

Tables: [tables.md](tables.md) (Markdown), [tables.tex](tables.tex) (LaTeX, booktabs). All numbers per row: [results.csv](results.csv). Example of a transient where the MSE network averages and eq. 8 picks the right candidates: [../multimodality/](../multimodality/).

## Setup

### Models

All four were trained on the same data with the same window settings (Δt = 10 ms, F = 20, H = 30, L = 15, seed 0, one training run each).

| Name in the paper | Run (`runs/`) | Parameters | Objective | Best epoch | Pi timing taken from |
|---|---|---|---|---|---|
| U-Net L, MSE | `unet_mse_all` | 2.4 M | MSE, one prediction | 11 | `unet_mse` (same architecture) |
| U-Net S, flow | `unet_s_all` | 0.13 M | flow matching, N = 4 | 98 | `unet_s` (same architecture) |
| U-Net M, flow | `unet_m_all` | 0.42 M | flow matching, N = 4 | 59 | `unet_m` (same architecture) |
| LSTM (Lu et al.), MSE | `lstm_all` | 0.09 M | MSE, one prediction | 33 | `lstm` (itself, `raw/bench_pi/bench_lstm.csv`) |

- **U-Net L** has the default U-Net size of `tools/flow_predictor` (the `unet_mse` architecture). It was trained for this comparison on all data (`runs/train_unet_mse_all.sh`, 2026-12-07), because the existing `unet_mse` saw only the floor runs. It is the MSE baseline because it is the strongest MSE network that runs fast on the Pi (8.5 ms). The MSE network of U-Net M size (`unet_m_mse_all`, 0.42 M) was 1–2 % worse (floor 55.5, chopsticks 76.7 mrad/s at 50 / 50).
- U-Net M: `base_channels` 16, `channel_mults` [1, 2, 4], `cond_dim` 128. U-Net S: `channel_mults` [1, 2], `cond_dim` 64.
- **LSTM:** the aperiodic-disturbance LSTM of Lu et al. (arXiv 2610.34849, Sec. 3.2) applied to the residual, `tools/flow_predictor/lstm.py` (mapping to this problem in `tools/flow_predictor/README.md`): 4 stacked frames of (IMU A gyro, command, v) over the 30 IMU samples, hidden 128, spectrally normalized output with a gain g from the training data, eq. (20) projection along the horizon. Trained 2026-12-10 (`runs/train_lstm_all.sh`, validation loss 0.664 vs 0.644 for U-Net L), test replay `runs/replay_lstm_all.sh`. With the paper's gain g = 1 (`lstm_g1_all`, not in the tables) the output norm is capped below √128 and it is much worse: 71.4 (floor) and 98.1 (chopsticks) mrad/s at 50 / 50.
- Both MSE U-Nets reached their best validation loss after 11 epochs and got worse after that; the flow models trained 4–9× longer.

### Data

- Train: floor s1–s3, chopsticks_s1, chopsticks_random s1–s3 (one IMU A mounting per group, `tools/flow_predictor/imu_a_mountings.yaml`).
- Validation: floor s4, chopsticks_random s4. Used for early stopping and to tune p0, p1 of eq. 8, separately per terrain and per M.
- **Test (all numbers here):** `gimbal_floor_s5` (2174 prediction origins) and `chopsticks_random_s5` (1146), never used for training or tuning.

### Accuracy metric

`tools/flow_predictor/replay_weighting.py` replays the control timing offline. The predictor runs every *period*. At each 10 ms controller tick in between, the newest prediction is read at t + T_a, and the flow candidates are reweighted with the IMU A gyro samples measured since t_k (eq. 8). The RMSE of the yaw rate ω_z against the IMU A gyro is averaged over all ticks. T_a = 50 ms throughout; predictor period 50 ms (as in the live test) and 100 ms.

- Flow, eq. 8: weighted mean of the M candidates ("flow eq.8").
- Flow, no weighting: plain mean of the M candidates ("flow mean").
- MSE U-Net: its single prediction, held over the period like the flow candidates ("det").
- Uncertainty (Table 3) from `tools/flow_predictor/evaluate.py` over the whole 200 ms horizon: CRPS of the candidates and coverage of their central 90 % interval. For the MSE network CRPS is its mean absolute error; coverage does not apply.

### Inference time

- **Pi:** `bench_models` on the gimbal Pi (Raspberry Pi 4, 1800 MHz, fan as on the robot, no other nodes), lab test of 2026-12-05 ([../../bags/predictor_test_20261205/TESTING_RESULTS.md](../../bags/predictor_test_20261205/TESTING_RESULTS.md)). 2 threads, the setting the predictor uses. Taken from step 2 (`taskset -c 1-3`, the predictor's cores) where it has the M, else from step 1 (not pinned; at M = 8 the two steps differ by < 0.2 ms for U-Net M).
- The benchmarked folders are `unet_mse`, `unet_s` and `unet_m`, trained on the floor only. The all-data models have the same architectures. On the laptop (i7-7600U, 1 thread, `raw/bench_laptop.csv`) the floor-only and all-data versions run at the same speed (U-Net M 9.0 vs 9.2 ms, U-Net S 4.3 vs 4.3 ms at M = 8).
- **Budget:** a prediction must last until the next one plus T_a, so p95 ≤ ~70 ms (F·Δt = 200 ms; `src/gimbal_predictor/models/README.md`).
- **Live node vs benchmark** (period 50 ms, while driving, with `imu_node` and the recorder running): U-Net L (MSE) median 13.7 / p95 19.5 ms (benchmark 8.5 / 8.6), U-Net S at M = 8 23.5 / 30.7 ms (19.0 / 20.9), U-Net M at M = 8 41.5 / 49.1 ms (30.7 / 31.1). The live node is 24–61 % slower in the median and has a longer tail.

## Results

Yaw RMSE in mrad/s at T_a = 50 ms, predictor period 50 ms (full tables, also for 100 ms, in [tables.md](tables.md)):

| Model | M | Pi median (ms) | Floor: no weighting / eq. 8 | Chopsticks: no weighting / eq. 8 |
|---|---|---|---|---|
| LSTM (Lu et al.), MSE | 1 | 1.4 | 50.7 | 77.0 |
| Physical model only | – | – | 111.1 | 140.8 |
| U-Net L, MSE | 1 | 8.5 | 54.4 | 76.2 |
| U-Net S, flow | 8 / 16 / 32 | 19.0 / 29.4 / 55.4 | 49.4 / 49.1, 48.9 / 48.5, 48.6 / 48.5 | 70.5 / 70.7, 69.8 / 69.7, 69.1 / 69.0 |
| U-Net M, flow | 8 / 16 / 32 | 30.7 / 54.5 / 101.7 | 49.8 / 49.3, 48.7 / 47.9, 48.6 / 47.2 | 71.9 / 71.6, 70.8 / 71.3, 70.3 / 69.4 |

1. **Flow vs MSE.** Every flow configuration is better than the MSE U-Net, although that network is 6–18× larger. At a 50 ms period the gain is 10–13 % on the floor and 6–9 % on the chopsticks; at a 100 ms period it is 9–13 % on the floor and 2–3 % on the chopsticks. Every network roughly halves the error of the physical model (floor 111 → 47–54 mrad/s).
2. **Where the gain comes from.** The flow candidates beat the MSE network most clearly right after command steps: in the first 0.2 s after a step the flow (U-Net M, M = 16) is 16–20 mrad/s better on the floor, more than 0.4 s after a step about 4 mrad/s ([../multimodality/stats.md](../multimodality/stats.md)).
3. **Eq. 8 weighting (Table 2).** With p0, p1 tuned on s4, the weighting improves the plain mean by 0–3 %; the gain grows with M (U-Net M floor: −1 % at M = 8, −3 % at M = 32) and is larger on the floor than on the chopsticks. In 2 of 12 cases at a 50 ms period it is slightly worse than no weighting (U-Net S M = 8 and U-Net M M = 16 on the chopsticks, ≤ 0.5 mrad/s). With p0 = p1 = 0 (gyro noise only) the weights collapse to an effective sample size of 2–8 and the error is 3–10 % *higher* than without weighting. The weighting matters most when the candidates split into two groups: there it improves the plain mean by 8 % (floor) and 3 % (chopsticks), elsewhere by about 1 % ([../multimodality/](../multimodality/)).
4. **Size vs M at equal Pi time.** U-Net S at M = 16 (29.4 ms) vs U-Net M at M = 8 (30.7 ms): 48.5 vs 49.3 (floor), 69.7 vs 71.6 (chopsticks). U-Net S at M = 32 (55.4 ms) vs U-Net M at M = 16 (54.5 ms): 48.5 vs 47.9, 69.0 vs 71.3. The smaller network with more candidates is as good or better, except by 1 % on the floor at the larger budget.
5. **What fits on the Pi.** The benchmark p95 is under 70 ms for everything except U-Net M at M = 32 (102 ms). U-Net M at M = 16 (p95 54.7 ms) and U-Net S at M = 32 (55.6 ms) fit the benchmark, but with the live-node slowdown above they would be close to the budget; not measured live. U-Net S at M = 16 (p95 29.6 ms) leaves a clear margin and is within about 1 % of the best configuration that fits (U-Net M at M = 16 on the floor, U-Net S at M = 32 on the chopsticks).
6. **LSTM (Lu et al.).** On the floor it beats the MSE U-Net (50.7 vs 54.4 mrad/s, period 50 ms) and is 3–7 % behind the flow models; on the chopsticks it is level with the MSE U-Net (77.0 vs 76.2) and 7–12 % behind the flow models. At a 100 ms period it is 1–2 % worse than the MSE U-Net on both runs. On the Pi it takes 1.4 ms (p95 1.6 ms, 2 threads; U-Net L 8.5 ms), the cheapest network; a deterministic network still averages over the uncertain transient timing after command steps, which the flow candidates and eq. 8 handle. On the chopsticks validation run its 50 ms prediction was 1.7× worse than the MSE U-Net's in the windows where the command changes within the horizon (95.7 vs 55.1 mrad/s, `evaluate.py`, 129 windows at stride 10, so noisy).
7. **Uncertainty (Table 3).** The candidates are too narrow at every M: the 90 % band covers 0.60–0.62 at M = 8 (ideal 0.70) and 0.71–0.74 at M = 32 (ideal 0.85). CRPS does not change with M (floor 22, chopsticks 39 mrad/s, vs a mean absolute error of 35 / 53 mrad/s for the MSE U-Net).

## Stride-1 results (all test origins)

`eval_stride1.py` scores the LSTM and U-Net S (M = 8, 16, 32; p0, p1 tuned on s4 at stride 2) on every s5 origin in the harness of [../gaussian_baseline/](../gaussian_baseline/). The origins, subsets and bootstrap are the same as there, and its MSE row equals that experiment's exactly. Summary: [raw/stride1/summary.json](raw/stride1/summary.json). Combined LaTeX table of all methods: [../comparison_table.tex](../comparison_table.tex) (`../comparison_table.py`).

Yaw RMSE, mrad/s, T_a = 50 ms, period 50 ms, with the paired difference and 95 % block-bootstrap interval:

| | Floor | Chopsticks |
|---|---|---|
| U-Net L, MSE | 51.1 | 80.6 |
| LSTM (Lu et al.) | 48.3 | 79.6 |
| U-Net S + eq. 8, M = 16 | 45.6 | 75.2 |
| U-Net M + eq. 8, M = 16 | 44.3 | 75.2 |
| LSTM − MSE U-Net | −2.9 [−4.8, −1.3] | −1.0 [−3.4, +1.2] |
| U-Net S eq. 8 (M = 16) − LSTM | −2.7 [−3.8, −1.6] | −4.4 [−7.0, −1.7] |
| U-Net S − U-Net M (both eq. 8, M = 16) | +1.2 [+0.4, +2.0] | −0.1 [−1.9, +1.6] |

![Section of the floor test run](fig_det_vs_flow_section.png)

*`fig_det_vs_flow_section.py`: floor s5, 315.9–318.2 s after the first window. This is the 2 s section with the largest summed gain of flow + eq. 8 (U-Net S, M = 8) over the deterministic U-Net L, plus 0.3 s before it. It is chosen for the gain, not typical. Predictor every ~50 ms (the origins nearest to a 50 ms grid). Each 10 ms tick uses the newest prediction for t + T_a. Section RMSE: 173 (deterministic) vs 95 mrad/s; whole run 51.1 vs 46.4. Most of the gain is the overshoot after the first command step (≈ 0.4 s). There the deterministic U-Net makes its single worst prediction of the floor run (t_k = 316.26 s, the origin with the largest error gap to flow + eq. 8). It cancels the physical model's response and predicts no motion for 100 ms, while the LSTM and the flow, given the same context, predict the swing. This is a failure of that network, not of the pipeline (its errors equal those of the evaluation). Only 3 origins of both test runs have a deterministic error > 500 mrad/s and > 3× that of flow + eq. 8. `fig_det_vs_flow_section.tex`: pgfplots version (reads the two `fig_det_vs_flow_section*.csv`).*

![One prediction before and after the gyro samples](fig_det_vs_flow_period.png)

*`fig_det_vs_flow_period.py`: the paper figure, one prediction at t_k = 352.44 s on the floor (40 ms after a command step). (a) At t_k the flow mean (U-Net S, M = 8) and the deterministic U-Net L almost coincide. Both predict the swing ~10 ms late: the error at t + T_a is 607 vs 569 mrad/s. (b) After 4 gyro samples eq. 8 puts the weight on the earliest candidates (ESS 1.4). The error at t + T_a is then 7 mrad/s, against 179 for the deterministic U-Net. The instant was found by searching both test runs for this pattern: flow mean within ~30 mrad/s of the deterministic U-Net at t_k, and eq. 8 below half of both errors at t + T_a after 4 samples. Over the whole 50 ms period at this origin, eq. 8 equals the plain mean (RMSE 302 vs deterministic 331), because the first samples carry no information yet. `fig_det_vs_flow_period.tex` is the pgfplots figure for the paper, with captions and the numbers filled in. It reads `Data/fig_det_vs_flow_period_{pred,gyro,cmd}.csv` (`--csv-prefix` sets the folder; `--inline` puts the data into the .tex).*

On all origins the ranking of the stride-10 replays holds. The flow models beat both deterministic networks, and U-Net S at M = 16 is within 1.2 mrad/s of U-Net M at M = 16 on the floor and level on the chopsticks, at about half the Pi time.

## Limits and open items

- **The test RMSE depends on which origins the replay uses.** `replay_weighting.py` takes every 10th origin (stride 10). With U-Net M at M = 16 (`../multimodality/find_examples.py`, same timing), the five offsets of that subsampling give floor eq. 8 RMSEs of 42.7–48.3 mrad/s and chopsticks 70.1–80.5 mrad/s. That spread is larger than the differences between flow configurations. Comparisons within one subset are paired and more stable: eq. 8 vs MSE −9 to −18 % (floor) and −3 to −11 % (chopsticks) over the five offsets, eq. 8 vs plain mean +0.2 to −3.3 %. **Before the paper: rerun the replays with `--stride 1`** (all origins).
- **One training run per model (seed 0) and no confidence intervals.** The differences between flow configurations (1–3 %) and the effect of the weighting are of the size that seeds or a different test run could change. Before the paper: train 2–3 seeds and/or bootstrap over the test windows.
- **LSTM Pi time** (`raw/bench_pi/bench_lstm.csv`): measured 2026-12-10 on the same Pi, `taskset -c 1-3`, all gimbal nodes stopped, 63–66 °C, 1800 MHz. The `unet_mse` reference in the same run (9.8 / 8.5 ms at 1 / 2 threads) equals the 2026-12-05 values, so the conditions match. Not measured in the live node.
- **The Pi times are those of the floor-only models of the same architecture**; the all-data models (`unet_mse_all`, `unet_s_all`, `unet_m_all`) were not timed on the Pi themselves (equal on the laptop, see above).
- **p0, p1** were tuned on s4 for each M and terrain (values in `results.csv`).
- These are offline replays against the IMU A gyro. The effect on the stabilization error of the camera is a separate experiment.

## Reproduce

```bash
paper_experiments/model_comparison/gather.sh     # only on the machine with runs/ (not in Git): copies the used results to raw/
python3 paper_experiments/model_comparison/collect.py   # tables.md, tables.tex, results.csv, fig_rmse_vs_pi_time.{pdf,png}
```

`collect.py` reads only `raw/`, so it runs from a fresh clone. The runs that produced `raw/`: `runs/retrain_terrain.sh` (training of `unet_m_all`), `runs/m32.sh` and `runs/m16_unet_s.sh` (M sweeps, s4 tuning, s5 replays, p0 = p1 = 0 ablation; the M = 8 ablation is in `runs/unet_m_all/is_ablation/`), `runs/train_unet_mse_all.sh` (training and s5 replay of the MSE U-Net), `runs/train_lstm_all.sh` and `runs/replay_lstm_all.sh` (LSTM). `raw/bench_laptop.csv`: laptop i7-7600U, 1 thread, 2026-12-07.
