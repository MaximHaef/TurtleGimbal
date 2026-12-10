# Plan: Gaussian baseline with live conditioning (is the multimodality real?)

## Goal

The method predicts M flow-matching candidates of the base angular velocity over the next F·Δt = 200 ms and reweights them live with the IMU A gyro (eq. 8, importance weighting). Earlier results suggest the candidates are partly multimodal: right after command steps, the timing of the base's response is uncertain. The MSE network averages over it, and eq. 8 picks the right candidates.

**Question:** is that multimodality real and does it matter, or would a **Gaussian** prediction with the **same live conditioning** do as well?

**Approach:** a Gaussian predictor over the whole horizon, conditioned on the same gyro samples with the same noise model as eq. 8 (a Kalman / Gaussian-process update). Then compare it with the flow + eq. 8 on the same origins, the same replay timing and the same metrics.

Read this whole file before starting. Results go into a new experiment folder `paper_experiments/gaussian_baseline/` (where this file is).

## Read first

1. `../../CLAUDE.md` and `../../../CLAUDE.md`: project rules and conventions.
2. `../README.md`, `../model_comparison/README.md` and `../multimodality/README.md`: the experiments this one extends, their numbers and their limits.
3. `src/gimbal_control/gimbal_control/proposal_weighting.py`: eq. 8 exactly as deployed (the noise model below comes from it).
4. `tools/flow_predictor/replay_weighting.py`: the offline replay of the control timing. Your evaluation must follow it.
5. `paper_experiments/multimodality/find_examples.py`: reuses the replay helpers, caches candidates, defines the "time since command step" and "bimodal" subsets, and draws the example figure. Reuse its functions instead of rewriting them.
6. `tools/flow_predictor/regression.py`, `flow_matching.py` and `train.py`: how the networks, the normalization (`ctx_mean/std`, `res_mean/std`) and the checkpoints work.

## Rules

- **Never** run, deploy to, or edit anything on the robot Pi or the gimbal Pi. Everything here is offline, on the laptop.
- Don't change the behaviour of existing code: `proposal_weighting.py`, `replay_weighting.py`, `train.py`, `evaluate.py`, `dataset.py`, `find_examples.py` and the predictor/control nodes. Add new files. If you must touch shared code, keep the old behaviour as the default and add a test. Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tools/flow_predictor`.
- Don't write into `src/gimbal_predictor/models/` (deployed models) or overwrite anything in `runs/`. New checkpoints go to new folders `runs/<new name>/`.
- `runs/` and `data/` are gitignored. As in `../model_comparison/`, copy the small result files the tables use into `paper_experiments/gaussian_baseline/raw/` with a `gather.sh`, and keep the script that builds the tables runnable from `raw/` alone. Bulky caches go in a gitignored `cache/`.
- numpy must stay < 2 (ROS Humble). Don't `pip install` anything without asking the user. torch, numpy, scipy and matplotlib are available.
- CPU only. Training the large U-Net took ~160 s/epoch on all data. Run long jobs in the background and don't run two heavy jobs at once.
- Units: rad/s internally; report in mrad/s with one decimal (as the existing tables do).
- Report what you find even if it contradicts the expectation. A tie between Gaussian and flow is a valid result.
- Don't commit or push unless the user asks. Ask the user before step 5 (optional) and before any change of scope.

## Definitions (must match the existing experiments)

- **Data.** Train: floor s1–s3, chopsticks_s1, chopsticks_random s1–s3. Validation: floor s4, chopsticks_random s4. **Test: `gimbal_floor_s5`, `chopsticks_random_s5`.** Data dirs `data/no_paper` and `bags`; IMU A mounting file `tools/flow_predictor/imu_a_mountings.yaml` (one mounting per group; pass it as `--mounting` everywhere).
- **Window.** Δt = 10 ms, F = 20 steps, 3 axes (wx, wy, wz). A prediction is the physical rollout + residual, shape (F, 3); the truth is the IMU A gyro at the same steps (`make_windows(...)['target']`).
- **Replay timing** (as in `replay_weighting.errors`): predictor period P (5 or 10 steps = 50 or 100 ms), T_a = a = 5 steps (50 ms). At controller tick n = 0 … P − 1 the gyro steps 1 … n are known, and the prediction is needed for step n + a. The error is averaged over the P ticks.
- **Eq. 8 noise model.** Measurement at step j, per axis: variance R_j = σ²_gyr,axis + p0 + j·p1. It is diagonal over the axes and independent between steps. σ²_gyr comes from `replay_weighting.rest_gyro_variance(run)`. eq. 8 uses **all 3 axes**.
- **p0, p1** are always tuned on the validation runs (s4), per terrain and per method, on the grids `P0_GRID`, `P1_GRID` of `replay_weighting.py`. The objective is the angular-velocity MSE over periods 50 and 100 ms at T_a = 50 ms. Then they are fixed for s5. Never tune on s5. The harness therefore also runs on `gimbal_floor_s4` and `chopsticks_random_s4`; stride 2 is enough there.
- **Origins:** use **every origin (stride 1)** for the final numbers. Earlier replays used stride 10, and the subset choice moved the floor RMSE by ±7 % (`../model_comparison/README.md`, limits). All methods are scored on the same origins.
- **Subsets** (from `find_examples.py`): time since the last command step (|Δω_z,cmd| > 0.05 rad/s), bins 0–0.1, 0.1–0.2, 0.2–0.4, ≥ 0.4 s. "Bimodal" origins: 2-means of the M = 16 flow yaw trajectories, separation ≥ 2, smaller cluster ≥ 20 %. Compute the subsets once, from the M = 16 flow candidates, and use the same masks for every method.

## Existing models and numbers (for sanity checks)

| Role | Checkpoint | Notes |
|---|---|---|
| Flow (the method) | `runs/unet_m_all/best.pt` | U-Net M, 0.42 M parameters, N = 4 Euler steps |
| Flow, small | `runs/unet_s_all/best.pt` | U-Net S, 0.13 M |
| MSE baseline | `runs/unet_mse_all/best.pt` | U-Net L, 2.4 M; 8.5 ms on the Pi |

At stride 10 (test s5, yaw, T_a = 50 ms, period 50 ms, mrad/s): MSE 54.4 floor / 76.2 chopsticks; U-Net M flow at M = 16 with eq. 8, 47.9 / 71.3. Tuned p0, p1 for U-Net M at M = 16: 0.01 / 0 on both terrains. At stride 1 the numbers will differ; the MSE row of the replay is deterministic and is the easiest check.

## Steps

### 1. Evaluation harness

Write `paper_experiments/gaussian_baseline/eval_conditioning.py`. Per test run, at stride 1, it computes for every origin and every method the replay errors at T_a = 50 ms for periods 50 and 100 ms. Methods:

- `physical`, `MSE` (held, as "det" in the replay);
- `flow mean` and `flow eq.8` at M = 16 (the deployable setting) and at M = 256 (the variant A sample set);
- the Gaussian methods of steps 2 and 3.

For each method, store the per-origin squared errors (3 axes) and the CRPS / coverage below, so subsets can be evaluated later. Cache the flow samples (they are the expensive part: M = 256 at stride 1 is ~22 k + 11 k origins × 256 samples). Use a fixed seed, and use the first 16 of the 256 samples as the M = 16 set, so the sets are nested.

Size: all 256 samples at stride 1 are ~33 k × 256 × 20 × 3 floats ≈ 2 GB (float32), and sampling takes roughly 1–2 h on the laptop. That was 3 min for M = 16 at stride 2 in `find_examples.py`, and this is ~32× more. So process origins in chunks. Per chunk, run eq. 8 on the 256 samples, and keep only what later steps need: the M = 16 subset (for the bimodal masks) and the fitted μ (60) and Σ (60 × 60) per origin (~0.5 GB for both runs). Don't hold all samples in memory. Run it in the background.

Check the harness first: at stride 10 with M = 16 and the s4-tuned p0, p1, it must reproduce `../model_comparison/raw/replay/unet_mse_all_gimbal_floor_s5.json` for the MSE and physical rows exactly. The flow rows depend on the noise draw, so they only need to be close.

### 2. Variant A: a Gaussian fitted to the flow's own samples (main test, no training)

Per origin, take the M = 256 flow samples, flattened to 60-dimensional vectors (20 steps × 3 axes). Fit the mean μ and the covariance Σ with shrinkage, Σ + λ·diag(Σ). Choose λ on s4 from {0, 1e-3, 1e-2, 1e-1}, together with p0, p1.

At tick n, condition on the observed steps o = 1 … n (3n dimensions) with R = diag(R_j per axis):

    μ_f|y = μ_f + Σ_fo (Σ_oo + R)⁻¹ (y − μ_o)        Σ_f|y = Σ_ff − Σ_fo (Σ_oo + R)⁻¹ Σ_of

Predict step n + a with μ_f|y. At n = 0 the prediction is μ, the sample mean. Use a Cholesky solve, batched over origins.

**The key comparison: eq. 8 on the same 256 samples vs this Gaussian.** Same network, same context, same samples, same noise model. The only difference is the shape assumption. Also report eq. 8 at M = 16 against the Gaussian from 256 samples. That makes the comparison generous to the Gaussian: if eq. 8 at M = 16 still wins, the result is robust.

### 3. Variant B: a trained Gaussian network (practical baseline for the paper)

A network that outputs the mean and a covariance over the horizon. It must be cheap on the Pi: one forward pass, plus a small solve per controller tick.

- **Mean:** frozen `runs/unet_mse_all` (its prediction, in normalized residual units via `Regression._predict`). The conditioned Gaussian then has exactly the MSE baseline as its n = 0 prediction, and any gain comes from the conditioning alone.
- **Covariance head:** low rank plus diagonal over the 60-dimensional normalized residual, Σ = L Lᵀ + diag(exp(s)), with L of shape (60, r) and r ∈ {4, 8}. Input: the frozen backbone's context encoding (`net.encode_context(self._norm_ctx(context))`) → a small MLP, 2 × 256, SiLU.
  - If the validation NLL stays poor, try a separate small context encoder trained with the head.
  - Use `torch.distributions.LowRankMultivariateNormal` for the loss.
- **Loss:** Gaussian negative log-likelihood of the normalized residual target (`ResidualDataset`, same splits, `--mounting`), mean frozen. Use AdamW, lr 3e-4, batch 256, the same warmup, EMA and early stopping on validation NLL as `train.py` (patience 15).
- **Units:** convert the covariance to physical units with `res_std` (per-axis scale). The physical rollout is deterministic, so the covariance of the prediction is that of the residual.
- **Code:** new files `tools/flow_predictor/gaussian_head.py` (module, loss, save/load) and `tools/flow_predictor/train_gaussian.py` (CLI in the style of `train.py`). Add a test that a saved and loaded model reproduces its outputs, and that conditioning on zero observations returns the mean. Checkpoints go to `runs/gauss_r4_all/` and `runs/gauss_r8_all/`. Pick r by validation NLL.
- **Conditioning:** as in variant A, with p0, p1 (and no λ) tuned on s4.

### 4. Metrics, uncertainty, statistics

- **RMSE (yaw, plus the 3-axis mean)** per method: on all origins, per since-step bin and on the bimodal subset, for periods 50 and 100 ms.
- **CRPS and 90 % coverage of the conditioned predictive distribution** at step n + a, averaged over ticks:
  - Gaussian: closed-form CRPS from μ_f|y and the variance on the diagonal of Σ_f|y.
  - Weighted samples (eq. 8): the weighted empirical CRPS, E_w|X − y| − ½ E_w,w'|X − X'|, and coverage from weighted quantiles.
  - This shows whether the Gaussian's uncertainty after conditioning is calibrated, against the samples'.
- **Confidence intervals** for the key differences (Gaussian − eq. 8, both variants; flow − MSE): a paired block bootstrap over origins with 1 s blocks (neighbouring origins are correlated), 1000 resamples, 95 % intervals. Report the differences with intervals, not only the point values.

### 5. Optional, ask the user first: a mixture of Gaussians

Only if variant A shows a clear gap. A mixture of K = 2–3 Gaussians is either fitted to the 256 samples (EM, shared shrinkage) or used as a mixture density head. Conditioning stays closed-form: Kalman-update each component, and reweight the components by their marginal likelihood N(y; μ_o,k, Σ_oo,k + R). If K = 2–3 closes most of the gap to eq. 8, that is direct evidence that the gap comes from multimodality.

### 6. Figure

Extend the example of `../multimodality/fig_multimodal_example.png` (floor s5, t = 403.84 s; use its drawing code) with the Gaussian:
- the variant B conditioned mean at n = 4;
- its ±2σ band from the diagonal of Σ_f|y;
- the variant A conditioned mean, if it differs visibly.

Output `fig_gaussian_vs_flow_example.{pdf,png}`. Also make one summary figure: RMSE by since-step bin for MSE, Gaussian A, Gaussian B and flow eq. 8, with the bootstrap intervals. Follow the style of the existing figures: same colours per role (MSE aqua `#00b894`, flow blue `#257de0`; use orange `#f47230` for the Gaussian), marker shape as a second cue, and direct labels.

### 7. Deliverables

In `paper_experiments/gaussian_baseline/`:
- `README.md`, in the style of `../model_comparison/README.md`: question, short answer, setup, results tables, limits, how to reproduce;
- the scripts, `gather.sh`, `raw/`, `tables.md`, `tables.tex`, `results.csv` and the figures.

Add a row to `../README.md`. Keep this `PLAN.md`, and note at its end what was done and what deviated.

Final message to the user: the short answer to the question, the key table (all origins plus the first 0.2 s after steps, per terrain), the confidence intervals, and anything that went wrong or was skipped.

## How to read the outcome

- **Flow + eq. 8 clearly better than both Gaussians,** especially right after command steps and on the bimodal subset, with intervals that exclude 0: the multimodality is real and the importance weighting is needed.
- **Gaussian ≈ eq. 8:** the uncertainty is effectively Gaussian. Small timing jitter is nearly linear, y(t + δ) ≈ y(t) + δ·y′(t), and a Gaussian with a covariance direction along y′ captures it. Then the paper should say so. Variant B would then be a cheaper deployable alternative (8.5 ms + a ≤ 15 × 15 solve per tick, against 30 ms for the flow at M = 8 on the Pi).
- **Variant A ≈ eq. 8 but variant B worse:** the shape is fine; the trained covariance head is the weak part.
- **Variant B > MSE but < eq. 8:** the conditioning helps and the sample shape adds more; this is the likely case.

## Not part of this plan

- Rerunning the replays of `../model_comparison/` at stride 1: a separate open item; the user decides.
- Measuring anything on the Pi.
- Changing the deployed predictor or control nodes.

## What was done and what deviated (2026-12-09)

All steps done except the optional step 5. Results, limits and how to reproduce are in `README.md`.

- **Step 1.** `eval_conditioning.py` with the stages sample / tune / eval / check. `check` reproduces the physical and MSE rows of `../model_comparison` exactly. Deviation: all M = 256 candidates are kept on disk in `cache/` (memory-mapped, processed in chunks, 3.1 GB), instead of only μ, Σ and the M = 16 subset, so the evaluation can be rerun without resampling (~1 h). The per-origin results go to `runs/gaussian_baseline/`. Subsets and intervals are computed in a separate `summarize.py`, and `collect.py` builds the tables from `raw/` only.
- **Step 2 (variant A).** As planned. On the floor, the tuned λ = 0.1 and p0 = 0 are at the edge of the grids; the grids were not extended.
- **Step 3 (variant B).** As planned, ranks 4 and 8; rank 8 is used (validation NLL 0.038 vs 0.244). The frozen features are precomputed once, and `train.fit` trains the head on them. The diagonal has a floor of 1e-4 in normalized units, and the last layer starts small, not at zero, because L = 0 is a saddle point of the NLL. The separate context encoder (`--features context`) is implemented but was not trained: the validation NLL was far below that of a constant diagonal Gaussian (0.04 vs 1.16).
- **Step 4.** As planned. Bootstrap over 1 s blocks, with paired intervals for the differences and per-method intervals for the figure. CRPS of the weighted candidates includes the pairs i = i'; coverage uses weighted midpoint quantiles. "3-axis mean" is the mean of the per-axis RMSEs.
- **Step 5 (mixture of Gaussians)** was not run: variant A shows no gap to eq. 8 (it is better), so there is nothing for the mixture to explain.
- **Step 6.** In the example figure, the 16 candidates and eq. 8 weights are those of the original figure (`../multimodality/cache`); Gaussian A uses this experiment's 256 candidates. The summary figure adds a second row with the paired differences, because the per-method intervals are too wide to compare methods.
- The palette validator of the dataviz guidance could not run (no `node` on the laptop). The colours are the ones the plan prescribes, and the marker shape is the second cue.
- Outside this folder: new files `tools/flow_predictor/gaussian_head.py`, `train_gaussian.py`, `test_gaussian_head.py`; three lines in `tools/flow_predictor/README.md`; a row in `../README.md`. No existing code was changed.
