# Gaussian baseline with live conditioning: is the multimodality real?

**Question:** the flow candidates (U-Net M, eq. 7) are weighted with the IMU A gyro (eq. 8, importance weighting). Their spread after command steps looks partly multimodal ([../multimodality/](../multimodality/)). Does the weighting need that sample shape? Or would a **Gaussian** prediction of the 200 ms horizon, conditioned on the same gyro samples with the same noise model (a Kalman / Gaussian-process update), do as well?

**Short answer:** a Gaussian does as well or better, *if its mean and covariance are those of the flow*. A Gaussian fitted to the same 256 flow candidates and conditioned on the gyro (**variant A**) beats eq. 8 on the same 256 candidates. The gap is −0.9 mrad/s on the floor and −1.2 mrad/s on the chopsticks (yaw, all test origins, 95 % intervals exclude 0). It also wins in the first 0.2 s after command steps and on the "bimodal" origins, where eq. 8 should have its advantage. Against eq. 8 at the deployable M = 16 the gap grows to −1.7 / −2.4 mrad/s. So for this model and data, the importance weighting does not need non-Gaussian structure: it acts like a linear-Gaussian update of the flow's distribution. The **trained Gaussian (variant B)** does not reproduce this. Variant B is the frozen MSE U-Net plus a learned rank-8 covariance. Its conditioning improves the MSE network by only 1.2 / 0.8 mrad/s, and it stays 5.6 / 4.6 mrad/s behind flow + eq. 8 at M = 16. The flow's lead over the MSE network comes mainly from a better mean prediction (flow plain mean vs MSE: −6.5 / −5.1 mrad/s), and secondly from the right covariance for the update. Variant B has neither: its mean is the MSE network's, and its covariance is about twice too wide. **For the paper:** the flow's advantage is its learned distribution, not multimodality. What the gyro reveals after a command step is mainly the *timing* of the transient, and a Gaussian with the flow's covariance captures that.

![RMSE by time since the last command step](fig_rmse_by_since_step.png)

*Yaw RMSE at t + T_a (T_a = 50 ms, predictor period 50 ms) on the test runs, by time since the last command step and on the bimodal origins (all origins, stride 1). Top: RMSE with 95 % block-bootstrap intervals. These intervals are wide because the error varies a lot between 1 s blocks. Bottom: paired differences against flow + eq. 8, which are much tighter, with 95 % intervals; "MSE − flow" is positive where the flow is better. Gaussian A (orange squares) is below flow + eq. 8 in every bin; Gaussian B (orange diamonds) is close to the MSE network.*

![Example: reversal on the floor](fig_gaussian_vs_flow_example.png)

*The example of [../multimodality/](../multimodality/) (floor s5, t = 403.84 s: command step from +0.76 to −0.40 rad/s 40 ms before t_k). (a) At t_k: the 16 flow candidates, the MSE U-Net and the ±2σ band of Gaussian B (whose mean is the MSE prediction). (b) After 4 gyro samples. The measured rate at 40 ms is +0.25 rad/s, and the predictions there are: eq. 8 +0.22, Gaussian A +0.25, Gaussian B +0.24, MSE −0.14. At the bottom of the swing (70 ms) the measurement is −1.02 rad/s, and the predictions are: Gaussian A −1.02, eq. 8 −0.95, Gaussian B −0.89, MSE −0.85. Yaw RMSE at T_a over this predictor period, in mrad/s: MSE 291, plain mean 343, eq. 8 223, Gaussian A 208, Gaussian B 230. The candidates and eq. 8 weights are those of the original figure. Gaussian A is fitted to this experiment's 256 candidates, which come from another noise draw.*

Tables: [tables.md](tables.md) (all numbers, both periods, uncertainty, 3-axis, tuned parameters), [tables.tex](tables.tex) (main table and differences, booktabs), [results.csv](results.csv) (long format).

## Setup

### Methods

All methods are scored on the same origins in the replay timing of `tools/flow_predictor/replay_weighting.py`. The predictor runs every period P (50 or 100 ms). At controller tick n = 0 … P − 1 the IMU A gyro is known at steps 1 … n, and the prediction is needed for step n + a (a = T_a / Δt = 5). The squared error is averaged over the P ticks.

| Name | What it is | Conditioning on the gyro |
|---|---|---|
| Physical model, MSE U-Net L | Rollout; `runs/unet_mse_all` (2.4 M, the MSE baseline of [../model_comparison/](../model_comparison/)) | none (held over the period) |
| Flow, plain mean / eq. 8, M = 16 and 256 | `runs/unet_m_all` (U-Net M, N = 4), one set of 256 candidates per origin (seed 0); the M = 16 set is the first 16 of them | eq. 8 weights (`proposal_weighting.py`), weighted mean |
| **Gaussian A** | Per origin: mean μ and covariance Σ of the 256 candidates over the whole horizon (20 steps × 3 axes = 60 dimensions), Σ + λ·diag(Σ) | Gaussian conditioning on the observed steps (below) |
| **Gaussian B** | Mean: frozen MSE U-Net L (so its n = 0 prediction *is* the MSE baseline). Covariance: Σ = L Lᵀ + diag(exp s) in normalized residual units, L of rank r = 8, from a 2 × 256 SiLU MLP on the frozen backbone's context encoding, scaled to rad/s by `res_std` | same |

Gaussian conditioning at tick n, on the observed dims o (steps 1 … n, 3n values):

    μ_f|y = μ_f + Σ_fo (Σ_oo + R)⁻¹ (y − μ_o),   Σ_f|y = Σ_ff − Σ_fo (Σ_oo + R)⁻¹ Σ_of,   R = diag(σ²_gyr,axis + p0 + j·p1)

R is the eq. 8 noise model, all 3 axes, independent steps. It is computed with a batched Cholesky solve (`tools/flow_predictor/gaussian_head.py: condition_gaussian`).

- **Tuning.** p0, p1 for each method (and λ ∈ {0, 1e-3, 1e-2, 1e-1} for variant A) are tuned on the validation runs s4 at stride 2. This is done separately per terrain and per method, on the grids of `replay_weighting.py`. The objective is the angular-velocity MSE summed over the axes, averaged over periods 50 and 100 ms at T_a = 50 ms, as `replay_weighting.tune`. The tuned values are then fixed for s5 (tables.md, Table 9).
- **Variant B training** (`tools/flow_predictor/train_gaussian.py`) uses the train / validation runs of the MSE checkpoint, with the Gaussian NLL of the normalized residual and the mean frozen. Settings as in `train.py`: AdamW, lr 3e-4, batch 256, warmup, EMA 0.999, early stopping on the validation NLL with patience 15. Validation NLL per dimension: rank 4 0.244 (epoch 36), rank 8 0.038 (epoch 50), constant diagonal Gaussian 1.157. Rank 8 is used (lowest validation NLL); both are in the tables. The features of the frozen backbone are precomputed, so one epoch takes ~6 s. Training was not tried with its own context encoder (`--features context`): the NLL was not poor (see Limits).

### Data, origins, subsets

- Test: `gimbal_floor_s5` (21 738 origins) and `chopsticks_random_s5` (11 452), **every origin (stride 1)**. Train / validation as in [../model_comparison/](../model_comparison/); IMU A mounting `tools/flow_predictor/imu_a_mountings.yaml`.
- Subsets, from `../multimodality/find_examples.py` (`analyse`), computed once from the M = 16 candidates and used for every method:
  - time since the last command step (|Δω_z,cmd| > 0.05 rad/s): 0–0.2 s after a step are 9 % (floor) and 14 % (chopsticks) of the origins;
  - bimodal (2-means of the yaw candidates, separation ≥ 2, smaller cluster ≥ 20 %): 1.8 % and 2.2 %.
- Intervals: paired block bootstrap over 1 s blocks of origins (435 and 230 blocks), 1000 resamples, 95 % percentile intervals of the RMSE difference (`summarize.py`).

### Harness check

At stride 10 the harness reproduces the physical and MSE rows of `../model_comparison/raw/replay/unet_mse_all_*.json` exactly (both runs, both periods). The flow eq. 8 rows at M = 16 differ only by the noise draw: floor 47.8 vs 47.9, chopsticks 70.5 vs 71.3 mrad/s ([raw/check_stride10.txt](raw/check_stride10.txt)). The harness's flow eq. 8 errors at M = 16 also equal those of `find_examples.analyse` for every origin (asserted in `eval_conditioning.py`). The CRPS and coverage functions were checked against brute force and Monte Carlo.

## Results

Yaw RMSE in mrad/s, T_a = 50 ms, predictor period 50 ms (100 ms and more in [tables.md](tables.md)):

| Method | Floor: all | Floor: 0–0.2 s after a step | Floor: bimodal | Chopsticks: all | Chopsticks: 0–0.2 s | Chopsticks: bimodal |
|---|---|---|---|---|---|---|
| Physical model only | 112.5 | 312.7 | 287.2 | 144.3 | 304.9 | 281.8 |
| MSE U-Net L | 51.1 | 119.8 | 111.5 | 80.6 | 153.4 | 146.3 |
| Flow + eq. 8, M = 16 | 44.3 | 101.2 | 85.1 | 75.2 | 141.1 | 150.4 |
| Flow + eq. 8, M = 256 | 43.5 | 99.6 | 82.5 | 74.1 | 139.2 | 151.3 |
| **Gaussian A** (256 samples) | **42.6** | **98.0** | **80.1** | **72.9** | **137.7** | 146.5 |
| Gaussian B (MSE mean + rank-8 cov.) | 49.9 | 118.1 | 112.2 | 79.8 | 152.7 | **141.4** |

Paired differences (mrad/s, 95 % intervals), period 50 ms:

| Difference | Floor: all | Floor: 0–0.2 s | Floor: bimodal | Chopsticks: all | Chopsticks: 0–0.2 s | Chopsticks: bimodal |
|---|---|---|---|---|---|---|
| Gaussian A − flow eq. 8, same 256 samples | −0.9 [−1.3, −0.5] | −1.7 [−3.4, +0.2] | −2.4 [−4.8, +0.3] | −1.2 [−1.6, −0.8] | −1.5 [−2.8, −0.2] | −4.7 [−8.5, −0.7] |
| Gaussian A − flow eq. 8, M = 16 | −1.7 [−2.2, −1.2] | −3.3 [−5.6, −1.0] | −5.0 [−7.5, −2.2] | −2.4 [−3.0, −1.6] | −3.4 [−5.8, −0.7] | −3.8 [−10.4, +1.7] |
| Gaussian B − flow eq. 8, M = 16 | +5.6 [+3.7, +8.0] | +16.9 [+8.0, +27.9] | +27.1 [+2.6, +61.6] | +4.6 [+2.8, +6.4] | +11.5 [+5.8, +17.3] | −9.0 [−27.7, +9.9] |
| Gaussian B − MSE (gain of the conditioning) | −1.2 [−1.6, −0.8] | −1.7 [−3.4, +0.1] | +0.7 [−5.1, +7.4] | −0.8 [−1.4, −0.2] | −0.7 [−3.1, +1.5] | −4.9 [−12.2, +0.4] |
| Flow eq. 8, M = 16 − MSE | −6.8 [−8.9, −5.0] | −18.6 [−28.1, −10.1] | −26.4 [−54.3, −5.7] | −5.4 [−6.9, −3.9] | −12.3 [−17.2, −7.4] | +4.0 [−12.2, +21.6] |

1. **Variant A vs eq. 8 (the key comparison).** With the same network, context, samples and noise model, the Gaussian update is better than the importance weighting in every subset and at both periods. The intervals exclude 0 on all origins of both terrains. In the first 0.2 s after a step and on the bimodal origins the point differences are larger (−1.5 to −4.7 mrad/s), but several intervals touch 0. There is no subset where eq. 8 is ahead. The Gaussian update also gains more over the plain mean of the same 256 candidates than eq. 8 does: −1.9 vs −1.0 mrad/s on the floor, −2.7 vs −1.4 on the chopsticks.
2. **Why the Gaussian can be better.** Eq. 8 can only reweight the candidates. Its prediction stays inside the range of the sample set, and the weights are noisy with a finite M: the mean effective sample size at M = 16 is 15.6, and right after a step it is 13.8. The Gaussian update instead regresses the future on the observed steps through the sample covariance. When the measured transient is later or deeper than most candidates, it can move beyond what reweighting reaches: in the example it reaches −1.02 rad/s at the bottom of the swing, where the eq. 8 weighted mean stays at −0.95. The timing uncertainty is close to linear (y(t + δ) ≈ y(t) + δ·y′(t)), and the covariance of the 256 samples holds that direction.
3. **Variant B.** The conditioning helps a little: −1.2 / −0.8 mrad/s over the MSE network on all origins, with intervals that exclude 0. But it recovers only a small part of the flow's lead. Two parts are missing:
   - **The mean.** The flow's plain mean is already 6.5 / 5.1 mrad/s better than the MSE network before any conditioning, and Gaussian B keeps the MSE mean by design.
   - **The covariance.** At t + T_a, Gaussian B's predictive standard deviation is about twice that of the candidates (44 vs 24 mrad/s on the floor), and its 90 % intervals cover 0.95–0.96. It is too wide, which also shrinks the gain from the update. Its marginal coverage on the validation runs was already 0.94.

   On the chopsticks' bimodal origins Gaussian B is better than the flow (141.4 vs 150.4), as is the MSE network (146.3). That subset is small (257 origins) and its intervals are wide.
4. **Uncertainty** (tables.md, Table 7). After conditioning, Gaussian A has the lowest CRPS (floor 18.5, chopsticks 29.1 mrad/s, vs 19.2 / 29.9 for eq. 8 at M = 256) and is closer to the nominal coverage (0.80 / 0.76 vs 0.77 / 0.75; nominal 0.90). Both are too narrow, as the candidates already are ([../model_comparison/](../model_comparison/), Table 3). Gaussian B is too wide (coverage 0.95–0.96) and has a higher CRPS (21.5 / 31.8).
5. **Consistency with earlier numbers.** At stride 1 every method is lower than at stride 10 on the floor (MSE 51.1 vs 54.4, flow eq. 8 at M = 16 44.3 vs 47.9) and higher on the chopsticks (80.6 vs 76.2, 75.2 vs 71.3). This is the subset effect noted in [../model_comparison/](../model_comparison/README.md#limits-and-open-items). The paired differences are stable: flow eq. 8 at M = 16 vs MSE is −13 % (floor) and −7 % (chopsticks), as at stride 2 in [../multimodality/](../multimodality/).

**Step 5 of the plan (mixture of Gaussians) was not run.** It was meant to explain a gap between variant A and eq. 8, and there is none: variant A is better.

## Limits

- **One flow model, one seed, one noise draw** per origin, and **one test run per terrain**. The bootstrap intervals cover the origin-to-origin variability within these runs, not differences between runs or training seeds.
- **Tuning at the grid edges.** For variant A on the floor, λ = 0.1 and p0 = 0 are at the edge of the prescribed grids. A wider grid could make variant A slightly better still; it would not change the conclusion.
- **Gaussian A is not deployable as is.** It needs the 256 flow candidates per inference (U-Net M at M = 256 is far beyond the Pi budget). The update itself is cheap: at most a 27 × 27 Cholesky solve per tick at a 100 ms period. The deployable version is a Gaussian fitted to M = 16 candidates or fewer, which was not evaluated here. With M = 16 the 60-dimensional covariance would need strong shrinkage or a low-rank form. Since this experiment shows the Gaussian update is the better use of the samples, that is the obvious next experiment.
- **Variant B's weaknesses are the frozen MSE mean and the overdispersed covariance head.** Possible next steps, none tried:
  - a higher rank (rank 8 ≫ rank 4 in NLL);
  - its own context encoder (`--features context`);
  - a flow-sample mean;
  - training the covariance head on the flow's own samples (distillation).

  The Pi time of variant B (MSE U-Net 8.5 ms + head + solve) was not measured.
- CRPS of the candidates is that of the weighted empirical distribution (pairs i = i' included), so it slightly penalizes M = 16 against M = 256. Coverage uses weighted quantiles at the sample midpoints; with this rule a perfect sampler reaches about 0.86 at M = 16 and 0.90 at M = 256.
- Offline replay against the IMU A gyro, as in [../model_comparison/](../model_comparison/); not a stabilization experiment.

## Reproduce

```bash
E=paper_experiments/gaussian_baseline/eval_conditioning.py; FP=tools/flow_predictor
python3 $E sample --runs gimbal_floor_s4 chopsticks_random_s4 --stride 2     # M = 256 candidates -> cache/ (~1 h for all four, 3.1 GB)
python3 $E sample --runs gimbal_floor_s5 chopsticks_random_s5 --stride 1
python3 $E sample --runs gimbal_floor_s5 chopsticks_random_s5 --stride 10    # only for the check
for r in 4 8; do python3 $FP/train_gaussian.py --mean runs/unet_mse_all/best.pt --data data/no_paper bags \
  --mounting $FP/imu_a_mountings.yaml --rank $r --out runs/gauss_r${r}_all > runs/gauss_r${r}_all.log; done   # ~6 min each
G="runs/gauss_r4_all/best.pt runs/gauss_r8_all/best.pt"
python3 $E tune --gauss $G      # s4, stride 2 -> runs/gaussian_baseline/tune_*.json (~10 min)
python3 $E eval --gauss $G      # s5, stride 1 -> runs/gaussian_baseline/perorigin_*_s1.npz (~5 min)
python3 $E check --gauss $G | grep -vE "origins, [0-9]+ s$" > runs/gaussian_baseline/check.txt
python3 paper_experiments/gaussian_baseline/summarize.py     # subsets + bootstrap -> runs/gaussian_baseline/summary.json
paper_experiments/gaussian_baseline/gather.sh                # copies the small result files to raw/
python3 paper_experiments/gaussian_baseline/collect.py       # tables.md, tables.tex, results.csv, fig_rmse_by_since_step (raw/ only)
python3 paper_experiments/gaussian_baseline/fig_example.py   # fig_gaussian_vs_flow_example (needs runs/, data/, both caches)
```

`collect.py` reads only `raw/`, so it runs from a fresh clone. Everything else needs `runs/` and `data/` (not in Git). The candidate cache in `cache/` (gitignored, 3.1 GB) can be deleted. The sampling rebuilds it bit for bit: the seed is set per batch of 32 origins.
