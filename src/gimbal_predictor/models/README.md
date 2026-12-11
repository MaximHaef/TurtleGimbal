# Residual models of the predictor node

Each folder is one exported network (eq. 7) that the `predictor` node can use. Select it by folder name with the `model` parameter (`gimbal_bringup/config/gimbal.yaml`) or at launch:

```bash
ros2 launch gimbal_bringup gimbal.launch.py model:=unet_s  # a folder name here
ros2 launch gimbal_bringup gimbal.launch.py model:=none    # physical model only
ros2 launch gimbal_bringup gimbal.launch.py model:=/home/pi/models/unet_v2   # any folder, by path
```

Folders are installed by `colcon build` (`setup.py`), so rebuild `gimbal_predictor` after adding or replacing one. A path (contains `/`) is loaded directly, without rebuilding.

| Folder | Network | Objective | Yaw RMSE at t + T_a | Laptop, 1 thread | Notes |
|---|---|---|---|---|---|
| `unet_m_all` | U-Net, 0.42 M | flow matching, N = 4 | see below | 8.9 ms (M = 8) | **Default in `gimbal.yaml`.** `unet_m` trained on floor + chopsticks; same size, so the same Pi time (40 ms) |
| `unet_s_all` | U-Net, 0.13 M | flow matching, N = 4 | see below | 3.9 ms (M = 8) | `unet_s` size trained on floor + chopsticks (`runs/unet_s_all`, epoch 98, exported 2026-12-09). Same yaw RMSE as `unet_m_all` at T_a = 50 ms at 0.45× the compute. Model of the A/B series 2 with the predictor on the robot Pi (`tools/stab_experiment/README.md`) |
| `unet_m` | U-Net, 0.42 M | flow matching, N = 4 | **0.037** / 0.046 | 8.9 ms (M = 8) | Floor only. Measured 40 ms on the Pi 4 at M = 8 |
| `unet_s` | U-Net, 0.13 M | flow matching, N = 4 | 0.040 / 0.048 | 4.3 ms (M = 8) | Fallback if `unet_m` is too slow on the Pi |
| `unet_mse` | U-Net, 2.4 M | deterministic (MSE) | 0.042 / 0.050 | 2.6 ms | One candidate (M = 1); safe choice for the Pi |
| `unet` | U-Net, 2.4 M | flow matching, N = 10 | 0.036 / 0.046 (M = 8, N = 4) | 89 ms (M = 8) | Too slow for the Pi 4 (estimate 0.4–0.9 s); reference |
| `dit` | DiT, 1.4 M | flow matching, N = 10 | | 59 ms (M = 8) | Too slow for the Pi 4; reference |
| `dit_mse` | DiT, 1.4 M | deterministic (MSE) | | 1.4 ms | One candidate (M = 1) |
| `lstm` | LSTM (Lu et al.), 0.09 M | deterministic (MSE) | see below | 0.3 ms | One candidate (M = 1). `runs/lstm_all`, floor + chopsticks. Pi 4: 1.4 ms (2 threads), `unet_mse` 8.5 ms |

Yaw RMSE in rad/s: offline replay of eq. 8 weighting (`tools/flow_predictor/replay_weighting.py`) on the validation run s4, M = 8, N = 4, for predictor period 50 ms / T_a 20 ms and 100 ms / 50 ms. Physical model alone: 0.086 / 0.106. Each folder has the evaluation and replay reports it was exported with.

`unet_m_all` (2026-12-07) was trained on floor s1–s3 and chopsticks_s1 + chopsticks_random s1–s3, validated on floor s4 + chopsticks_random s4, with one IMU A mounting per mounting group (`tools/flow_predictor/imu_a_mountings.yaml`; IMU A moved during the chopsticks session). Its `R_BA` is the mounting of chopsticks_random_s4. Yaw RMSE on the held-out test runs (s5, same replay settings):

| Test run | `unet_m_all` | `unet_m` (floor only) | flow on chopsticks only | deterministic (MSE), all data | Physical model |
|---|---|---|---|---|---|
| gimbal_floor_s5 | **0.040** / **0.049** | 0.042 / 0.050 | 0.050 / 0.059 | 0.049 / 0.057 | 0.090 / 0.119 |
| chopsticks_random_s5 | **0.062** / **0.105** | 0.083 / 0.114 | 0.065 / 0.110 | 0.073 / 0.109 | 0.134 / 0.163 |

p0, p1 of eq. 8 were tuned on the s4 runs (p0 ≈ 0.01, p1 ≈ 1e-4 (rad/s)², nearly uniform weights: effective sample size 7–8 of 8) and kept fixed on s5. The weighting helps only at short T_a: about 5 % over the plain mean of the candidates at T_a = 20 ms, about 1 % at 50 ms, none at 100 ms. With p0 = p1 = 0 (gyro noise only) the weights collapse onto about 2 candidates and the error is 7–10 % larger than without weighting at T_a ≥ 50 ms.

`unet_s_all` against `unet_m_all` at the same M = 8 (s5, 50 ms predictor period, eq. 8; reports in the model folders; `unet_s_all`'s replay used p1 = 1e-3 instead of 1e-4, which changes little): yaw RMSE at T_a = 50 ms floor 0.0491 vs 0.0493, chopsticks 0.0707 vs 0.0716; at T_a = 20 ms floor 0.0424 vs 0.0404, chopsticks 0.0628 vs 0.0612. Laptop, 1 thread: 3.9 vs 8.7 ms.

More candidates (s5, eq. 8 tuned on s4 for each M, yaw RMSE at 50 ms / 20 ms): `unet_m_all` floor 0.040 / 0.039 / 0.037 and chopsticks 0.061 / 0.061 / 0.060 at M = 8 / 16 / 32; the gain comes from the weighting, the plain mean barely changes. A small U-Net trained on the same data (`unet_s_all`, `unet_s` size, exported 2026-12-09) is as good as `unet_m_all` at equal cost (laptop time ≈ half, so M = 16 vs M = 8, or M = 32 vs M = 16), within 1–2 %. The candidates are too narrow at every M: the 90 % band covers 60–62 % at M = 8 (ideal 70 %) and 71–74 % at M = 32 (ideal 85 %), CRPS is unchanged.

The other models: `runs/<name>/best.pt` of 2026-12-05, trained on s1–s3, validated on s4, Δt = 10 ms, F = 20, H = 30, L = 15. `unet_m` and `unet_s` were trained for up to 120 epochs (`runs/unet_m`, `runs/unet_s_long`); their sizes are in `model.yaml` (`source.net_args`) and in `tools/flow_predictor/README.md`. A small DiT (0.21 M, `runs/dit_s_long`) was not exported: it did not beat `unet_mse` at 100 ms / 50 ms.

## Folder contents

| File | Content |
|---|---|
| `model.onnx` | Flow: inputs `context` (B, d_c) and `noise` (B, M, F, 3), output `residual` (B, M, F, 3). Deterministic: input `context`, output (B, 1, F, 3). Normalization and the N Euler steps are in the graph; units rad/s, m/s |
| `model.yaml` | Training settings the node uses instead of its own parameters: `window` (dt, F, H, L, τ_v, τ_ω, timeouts), `imu_period`, `R_BA` (IMU A mounting), `num_steps` (N), source checkpoint |
| `eval_val.txt` | Validation report of `evaluate.py`, if it existed next to the checkpoint |

N is fixed in the graph; M (`num_samples`) is chosen in `gimbal.yaml`. Export again with another `-N` to change N.

## Add a model

```bash
python3 tools/flow_predictor/export_onnx.py runs/<run>/best.pt --name <name> [-N 10]
colcon build --packages-select gimbal_predictor
```

The export checks ONNX Runtime against PyTorch (max error < 1e-4 rad/s) and refuses to overwrite a folder without `--force`. Needs `onnx` and `onnxruntime`, see below.

## What the node does with a model

- **Context** as in training (`gimbal_predictor/context.py`, same vector as `tools/flow_predictor/dataset.py`, checked by `tools/flow_predictor/test_export.py`): last L `/base_command` messages, v from `/odom`, last H samples of `/gimbal/imu_a` rotated into B with `R_BA`.
- **Rollout** (eq. 6) from v (`/odom`) and the newest IMU A yaw rate (Paper_changes.md §7), with the model's τ_v, τ_ω, Δt and F. A different value in `gimbal.yaml` is ignored with a warning.
- **Output:** rollout + residuals on `/gimbal/prediction` (`gimbal_interfaces/BaseMotionCandidates`), the rollout alone on `/gimbal/physical_prediction`.
- No prediction (warning) if a command, odometry or IMU sample is missing or too old, or if there is a gap, with the limits of `make_windows`.

**Conditions the model depends on:**
- **Clocks:** IMU A (gimbal Pi stamps) is compared with t_k (robot Pi stamp), as in the training data, so chrony must be running (T5). Without sync, the context is rejected ("newest IMU A sample more than … before t_k") or silently shifted.
- **IMU A rate:** the history is taken by sample index. `report_interval` must be the training value (`imu_period`, 10 ms); the node warns if the measured period differs by more than 20 %.
- **IMU A topic and calibration:** `/gimbal/imu_a` with the same `calibration_file` as during data collection.
- **IMU A mounting:** the context is IMU A rotated into B with `R_BA` from `model.yaml` (`R_BA_source` says which run it comes from). After IMU A is remounted or moved, measure the mounting again (`tools/flow_predictor/imu_mounting.py --up gyro` on a short run with turns) and pass the file with the node parameter `mounting_file`; no retraining is needed. IMU A moved on 2026-12-05 (ARCHITECTURE.md §5.3).

## Dependencies on the gimbal Pi

```bash
pip install onnxruntime     # CPU, aarch64 wheels on PyPI
```

On the laptop, `pip install --user onnx onnxruntime` may upgrade numpy to 2.x, which breaks scipy and ROS Humble. Pin it: `pip install --user onnx onnxruntime "numpy<2"` and check `python3 -c "import numpy; print(numpy.__version__)"` afterwards. onnx needs `ml_dtypes >= 0.5`.

## Benchmark on the gimbal Pi (T3)

`bench_models` times every installed model in ONNX Runtime for several thread counts and M (N is fixed per model; the `per eval` column scales to other N). It needs numpy, onnxruntime and PyYAML only.

**Budget:** a prediction arrives one inference time after t_k and must last until the next one plus T_a. With F·Δt = 200 ms and T_a ≈ 20–50 ms, that is roughly 2 · inference + T_a ≤ 200 ms, so **p95 ≤ ~70 ms** for the configuration in use.

Full lab test (install, benchmark, live run with the robot, bags): [../TESTING.md](../TESTING.md). Running the predictor on the robot Pi instead: [../ROBOT_PI.md](../ROBOT_PI.md). Benchmark only:

1. `pip install onnxruntime`, then `colcon build --packages-select gimbal_interfaces gimbal_predictor` and `source install/setup.bash`. `ros2 run gimbal_predictor bench_models --help` works.
2. No other gimbal nodes running, cooling as in operation. Quick pass over all models (a few minutes; the big flow models at M = 32 take seconds per call):
   `ros2 run gimbal_predictor bench_models --samples 1 8 32 --reps 15 --csv ~/bench_all.csv`
3. On the cores the predictor will get (core 0 left for the control loop):
   `taskset -c 1-3 ros2 run gimbal_predictor bench_models --threads 1 2 3 --samples 4 8 16 --csv ~/bench_cores.csv`
4. Sustained load with the configuration you would use, for 5 minutes: e.g.
   `taskset -c 1-3 ros2 run gimbal_predictor bench_models unet_m --threads 2 --samples 8 --sustain 300`.
   The median must not creep up, and `throttled=0x0` must stay (temperature below ~80 °C, T8).
5. Later, repeat step 4 while gimbal_control and vision run, for the real load.
6. Keep the CSV files and the printed CPU state; the measured values go into ARCHITECTURE.md §5.3 (M, N) and §5.2 (T3).

**`lstm`** (2026-12-10, `taskset -c 1-3`, all gimbal nodes stopped): median 1.5 / 1.4 ms, p95 1.7 / 1.6 ms at 1 / 2 threads; `unet_mse` in the same run 9.8 / 8.5 ms, as on 2026-12-05. CSV: `paper_experiments/model_comparison/raw/bench_pi/bench_lstm.csv`. Not measured in the live node yet.

Laptop reference (i7-7600U, 1 thread): `unet` 18 / 89 / 332 ms at M = 1 / 8 / 32 (N = 10), `unet_mse` 2.6 ms, `dit_mse` 1.4 ms; more sizes in `tools/flow_predictor/README.md`. The Pi 4 is expected 5–10× slower. Set `inference_threads` so the control loop's core stays free.
