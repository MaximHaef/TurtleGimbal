# Flow-matching residual predictor

Networks, dataset and training for the learned part of the disturbance predictor (paper Sec. II-B-2, eq. 7). The networks generate M candidate residual trajectories R̂_k ∈ ℝ^{F×3} for the IMU A gyro ω (base angular velocity), conditioned on C_k. The context and the residual deviate from the paper (`Paper_changes.md` §7). Training runs off the Pi; `export_onnx.py` writes a model folder that the predictor node runs with ONNX Runtime (`src/gimbal_predictor/models/README.md`).

| File | Content |
|---|---|
| `flow_matching.py` | `FlowMatching`: wraps a velocity network; training loss, Euler sampling, normalization, export wrapper |
| `unet.py` | `UNet1D`: 1D temporal U-Net over the F steps, FiLM conditioning |
| `dit.py` | `DiT`: transformer with one token per prediction step, adaLN-Zero conditioning |
| `regression.py` | `Regression`: deterministic baseline, same backbone trained with MSE (`train.py --objective mse`) |
| `lstm.py` | `LSTMNet`: LSTM of Lu et al. (arXiv 2610.34849, Sec. 3.2) as a deterministic baseline (`train.py --model lstm`); see below |
| `layers.py` | `VelocityNet` interface, `pack_context`, time and context embeddings |
| `imu_mounting.py` | Estimates the IMU A mounting rotation ᴮR_A from the runs; `--up gyro` on rough ground; `--group` for data where IMU A moved |
| `dataset.py` | `load_run`, `make_windows`, `ResidualDataset`: contexts and residual targets from bag exports; split by run |
| `train.py` | Training with validation, EMA weights, early stopping |
| `evaluate.py` | RMSE, CRPS and interval coverage against the physical model and persistence |
| `export_onnx.py` | Checkpoint → `src/gimbal_predictor/models/<name>/` (`model.onnx` + `model.yaml`) for the predictor node; checks ONNX Runtime against PyTorch |
| `replay_weighting.py` | Offline replay of the proposal weighting (eqs. 8, 9, `gimbal_control/proposal_weighting.py`) against a deterministic checkpoint: error at t + T_a over the ticks of one predictor period. Method `anchored` = newest gyro + predicted change (Paper_changes.md §11) |
| `gaussian_head.py` | Gaussian baseline: frozen MSE mean + low-rank covariance head over the horizon (`GaussianPredictor`), and `condition_gaussian`, the Kalman update on the gyro samples (Gaussian counterpart of eq. 8; `paper_experiments/gaussian_baseline/`) |
| `train_gaussian.py` | Trains the covariance head by Gaussian NLL on a frozen `--objective mse` checkpoint (reuses `train.fit`) |
| `test_gaussian_head.py` | Gaussian baseline: save/load, NLL, conditioning (no observation = prior, dense formula) |
| `test_flow_matching.py` | Shapes, gradients, determinism, and a toy bimodal learning test |
| `test_regression.py` | Deterministic baseline: equal samples, same parameter count, learns a function |
| `test_lstm.py` | LSTM: features of each step, spectral norm and output bound, eq. (20) projection, gain, learns a function |
| `test_export.py` | Export matches PyTorch (U-Net, DiT, flow, MSE); the node's context (`gimbal_predictor/context.py`) equals `make_windows`; rejected windows |
| `test_dataset.py` | No look-ahead, targets, dropped windows, mounting, split, training step, metrics (synthetic runs) |

## Train on recorded runs

From the repo root. Needs `torch`, `numpy`, `scipy`, `pandas`, `pyyaml`, no ROS. `data/` and `runs/` are in `.gitignore`.

```bash
# 1. once per bag: CSV export
python3 tools/excitation/export_bag.py data/no_paper/<bag>
# 2. once per IMU A mounting: writes data/no_paper/imu_a_mounting.yaml
python3 tools/flow_predictor/imu_mounting.py data/no_paper
# 3. train (--model unet or dit); writes best.pt and log.csv to --out
python3 tools/flow_predictor/train.py --data data/no_paper --model unet --out runs/unet
#    deterministic baseline with the same backbone (MSE instead of flow matching)
python3 tools/flow_predictor/train.py --data data/no_paper --model unet --objective mse --out runs/unet_mse
# 4. compare models on the validation run; use the test run once, at the end
python3 tools/flow_predictor/evaluate.py runs/unet/best.pt --data data/no_paper
python3 tools/flow_predictor/evaluate.py runs/unet/best.pt --data data/no_paper --split test
# 5. weighting (eq. 8) vs deterministic: tune p0, p1 on val, then use them on test
python3 tools/flow_predictor/replay_weighting.py --flow runs/unet/best.pt --det runs/unet_mse/best.pt --data data/no_paper --tune
# 6. export for the predictor node (needs onnx, onnxruntime), then rebuild gimbal_predictor
python3 tools/flow_predictor/export_onnx.py runs/unet/best.pt --name unet -N 10
```

One epoch of the default U-Net on three runs takes about 100 s on the 4-core laptop CPU; `--device auto` uses a GPU if there is one.

**Windows** (`make_windows`): one per `/base_command` stamp t_k, the instant the predictor node uses.

| Part | Content |
|---|---|
| Context (d_c = 121) | last L = 15 commands (v, ω_z), odometry v at t_k, last H = 30 IMU A gyro samples ω in B. Everything has a stamp ≤ t_k. The accelerometer is not used |
| Physical rollout | angular velocity of `gimbal_predictor.physical_model.rollout` with u_k held, from odometry v and the newest IMU A yaw rate. τ_v, τ_ω from `gimbal.yaml` |
| Target | IMU A ω at t_k + jΔt, j = 1..F (F = 20, Δt = 10 ms), not filtered |
| Residual | target − rollout, so prediction = rollout + residual |

Windows outside the sequence, across an IMU gap > 30 ms or a command gap > 50 ms, or with odometry older than `state_timeout` are dropped; the counts are printed. The split is by run (default: train s1 s2 s3, validation s4, test s5), because neighbouring windows overlap. Δt, F, H and L are training settings, not decided values (ARCHITECTURE.md §5).

**Several data folders.** `--data` takes several folders (e.g. `data/no_paper bags`). Runs are named by their full directory name, the start of it (`chopsticks_random_s4`), or a unique part (`s4`); a name that matches more than one run is an error. `evaluate.py` and `replay_weighting.py --runs` evaluate any checkpoint on chosen runs, so models trained on different splits can be compared on the same run.

**Robot Pi clock errors.** `load_run` compares the stamps of `/odom` and IMU A with the bag receive time. If the robot Pi clock is off by more than 1 s (it was not synced, e.g. `chopsticks_random_s2`: 267 days), the robot Pi stamps are shifted onto the gimbal Pi clock; the dataset printout says so. Smaller offsets are left alone.

**IMU A mounting groups.** IMU A moved on 2026-12-05, when it was re-wired: the gyro turn axis of the chopsticks runs is 3.9° (before) and 6.7° (after) away from the floor runs. `imu_a_mountings.yaml` holds one R_BA per group (`imu_mounting.py --up gyro --group`); `train.py --mounting imu_a_mountings.yaml --deploy-run <run>` rotates each run with its own R_BA and stores the mounting of `<run>` as the model's R_BA (the one the predictor node uses, replaceable by the node parameter `mounting_file`). Up comes from the gyro turn axis because the robot rests tilted on the chopsticks.

```bash
# floor + chopsticks, one R_BA per mounting group
python3 tools/flow_predictor/train.py --data data/no_paper bags --mounting tools/flow_predictor/imu_a_mountings.yaml \
  --deploy-run chopsticks_random_s4 --train-runs gimbal_floor_s1 ... chopsticks_random_s3 \
  --val-runs gimbal_floor_s4 chopsticks_random_s4 --test-runs gimbal_floor_s5 chopsticks_random_s5 --out runs/unet_m_all
python3 tools/flow_predictor/evaluate.py runs/unet_m_all/best.pt --data data/no_paper bags --runs chopsticks_random_s4
```

Exporting the chopsticks bags needs `rosbags` ≥ 0.9.20 (`Stores`): `pip install --user --upgrade rosbags "numpy<2"`.

**Reading the evaluation:** the network should beat `physical` and `persistence`. The tables are also split by whether the command stays constant in the horizon, because a later command change cannot be known at t_k. With M samples, a perfect sampler covers slightly less than 50 % / 90 %; the ideal value is printed.

## Use

```python
from flow_matching import FlowMatching
from unet import UNet1D          # or: from dit import DiT

net = UNet1D(horizon=F, dim=3, context_dim=cfg.context_dim)   # DiT(...); cfg = dataset.WindowConfig
fm = FlowMatching(net)                                         # sigma_min=0, tau_sampling="uniform"
fm.set_normalization(contexts, residuals)                      # training-set statistics, stored as buffers

# training: contexts (B, d_c) and residuals (B, F, 3) from dataset.ResidualDataset
loss = fm(residuals, contexts)        # flow-matching loss, same as fm.loss(...)
loss.backward()

# inference: M samples, N Euler steps -> (B, M, F, 3) in rad/s
R_hat = fm.sample(contexts, num_samples=M, num_steps=N)
```

- **Loss** (`loss`, `forward`): linear path Z^τ = (1 − (1 − σ_min)τ) Z⁰ + τR, regressing v_η onto R − (1 − σ_min) Z⁰. `reduction="none"` gives the per-sample loss, e.g. for weighting.
- **Sampling** (`sample`): eq. (7) with Δτ = 1/N. The context is encoded once and shared by all M samples and N steps. `enable_grad=True` keeps the graph through the whole integration, so a loss on the generated trajectories can also be back-propagated. `return_path=True` returns every Z^{τ_n}.
- **Normalization:** C_k mixes m/s and rad/s, so contexts are normalized per feature and residuals per channel inside the module. Inputs and outputs are in physical units.
- **Export:** `fm.sampler(N)` is a module with `forward(context, noise)`, where noise is (B, M, F, 3). N is fixed and unrolled. `export_onnx.py` exports it with the TorchScript exporter (`dynamo=False`, opset 17): B and M stay dynamic, one file. The dynamo exporter gave wrong DiT outputs, and `nn.MultiheadAttention`'s fused fast path has to be off for the TorchScript exporter. Away from the training contexts (e.g. `randn` in physical units) the DiT flow amplifies float rounding (10⁻³ rad/s), so the check uses contexts drawn from the training statistics.

## LSTM baseline (Lu et al.)

`lstm.py` applies the aperiodic-disturbance LSTM of Lu et al., "Physics-Informed and Data-Driven Composite Disturbance Separation and Predictive Control for Airborne Electro-Optical Gimbals" (arXiv 2610.34849, eqs. 19, 20, S9), to the residual of this predictor. It is deterministic, so it is trained with the MSE objective (`Regression`) and exported like the MSE U-Net (`context -> residual (B, 1, F, 3)`); the predictor node needs no change.

| Paper | Here |
|---|---|
| φ_k = joint angles and rates, previous torque, sin/cos of the angles | φ_j = IMU A gyro ω_j in B, command u held at sample j, odometry v at t_k (repeated) |
| ψ_k = [φ_k, …, φ_{k−3}] (eq. 19) | same, `frames` = 4, over the H IMU samples of the context |
| LSTM with a persistent state over the whole trajectory | from a zero state over the H samples of one context (stateless node) |
| Output W_out/‖W_out‖₂ h + b (2 values) | g·W_out/‖W_out‖₂ h + b, the F × 3 residual from the last hidden state |
| Projection of magnitude and rate (eq. 20) between control steps | between neighbouring horizon steps, bounds = (1 + `bound_margin`) × training maximum, eval mode only |
| Lead correction = linear extrapolation + learned residual (eq. 25) | physical rollout + learned residual |

The command held at each IMU sample is found by assuming that both histories end at t_k and span the same time (H = 30 at 100 Hz, L = 15 at 50 Hz), which is right to one IMU sample. The **output gain g** is the one change to the architecture: with g = 1 (the paper), ‖R − b‖₂ < √hidden. That caps the 60-value trajectory, not just 2 values: with hidden 128, 10 % of the training windows (floor + chopsticks) have a normalized residual norm above √128, mostly transients after command steps. `out_gain: "auto"` (default) sets g = max(1, max ‖R‖ / √hidden) from the training residuals; `out_gain: 1.0` is the paper. Other `--net-args`: `hidden` (128; the paper gives none), `layers` (1), `frames` (4), `bound_margin` (0.25, `null` = no projection).

```bash
python3 tools/flow_predictor/train.py --data data/no_paper bags --mounting tools/flow_predictor/imu_a_mountings.yaml \
  --deploy-run chopsticks_random_s4 --model lstm --epochs 120 --patience 15 <splits as above> --out runs/lstm_all
python3 tools/flow_predictor/export_onnx.py runs/lstm_all/best.pt --name lstm
```

The ONNX graph uses the ONNX `LSTM` operator; the norm ‖W_out‖₂ of the trained weight becomes a constant in it (ONNX has no SVD).

## Choices left open

H, F, M and N are TBD (ARCHITECTURE.md §5), so every class takes them as arguments. The test uses small placeholder values only. Each inference costs M·N network evaluations, so check the Pi 4 inference time (T3) before choosing them. `train.py --net-args '<JSON>'` sets the network size (keyword arguments of `UNet1D` / `DiT`); it is stored in the checkpoint.

Inference time in ONNX Runtime, laptop (i7-7600U), 1 thread, F = 20, H = 30; the Pi 4 is estimated 5–10× slower (not measured):

| Network | `--net-args` | Parameters | M = 8, N = 4 | M = 32, N = 10 |
|---|---|---|---|---|
| U-Net default | `{}` | 2.44 M | 32 ms | 320 ms |
| U-Net middle (`unet_m`) | `{"base_channels": 16, "channel_mults": [1, 2, 4], "blocks_per_level": 1, "cond_dim": 128, "context_hidden": 128}` | 0.42 M | 8.9 ms | 79 ms |
| U-Net small (`unet_s`) | `{"base_channels": 16, "channel_mults": [1, 2], "blocks_per_level": 1, "cond_dim": 64, "context_hidden": 128}` | 0.13 M | 4.3 ms | 38 ms |
| DiT default | `{}` | 1.39 M | 23 ms | 229 ms |
| DiT small (`dit_s`) | `{"hidden": 64, "depth": 2, "heads": 4, "context_hidden": 128}` | 0.21 M | 5.3 ms | 47 ms |

The deterministic models need one evaluation (U-Net default 2.6 ms, DiT default 1.4 ms).

Results (validation run s4, `replay_weighting.py -M 8 -N 4`, yaw RMSE at t + T_a for period 50 ms / T_a 20 ms): U-Net default 0.036, `unet_m` 0.037, `unet_s` 0.040 (120 epochs; 0.047 after 40), DiT small 0.041, deterministic U-Net default 0.042, physical model 0.086. Reducing M·N from 32·10 to 8·4 costs little (0.034 → 0.036 for the default U-Net); the network size matters more. The small networks need more epochs (`--epochs 120 --patience 15`): at 40 epochs their validation loss was still falling.

## Test

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tools/flow_predictor -p no:cacheprovider
```

Takes about 80 s on the laptop CPU, most of it in the toy training runs.
