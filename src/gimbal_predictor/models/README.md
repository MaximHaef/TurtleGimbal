# Residual models of the predictor node

Each folder is one exported network (eq. 7) that the `predictor` node can use. Select it by folder name with the `model` parameter (`gimbal_bringup/config/gimbal.yaml`) or at launch:

```bash
ros2 launch gimbal_bringup gimbal.launch.py model:=dit     # a folder name here
ros2 launch gimbal_bringup gimbal.launch.py model:=none    # physical model only
ros2 launch gimbal_bringup gimbal.launch.py model:=/home/pi/models/unet_v2   # any folder, by path
```

Folders are installed by `colcon build` (`setup.py`), so rebuild `gimbal_predictor` after adding or replacing one. A path (contains `/`) is loaded directly, without rebuilding.

| Folder | Network | Objective | Notes |
|---|---|---|---|
| `unet` | U-Net, 2.4 M | flow matching, N = 10 | Lowest validation error; default in `gimbal.yaml` |
| `dit` | DiT, 1.4 M | flow matching, N = 10 | |
| `unet_mse` | U-Net | deterministic (MSE) | One candidate (M = 1), for comparison |
| `dit_mse` | DiT | deterministic (MSE) | One candidate (M = 1), for comparison |

All four: `runs/<name>/best.pt` of 2026-12-05, trained on s1–s3, validated on s4 (`eval_val.txt`), Δt = 10 ms, F = 20, H = 30, L = 15.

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
- **IMU A topic and calibration:** `/gimbal/imu_a` with the same `calibration_file` as during data collection. Retrain (and export) after remounting IMU A, since `R_BA` is part of the model.

## Dependencies on the gimbal Pi

```bash
pip install onnxruntime     # CPU, aarch64 wheels on PyPI
```

On the laptop, `pip install --user onnx onnxruntime` may upgrade numpy to 2.x, which breaks scipy and ROS Humble. Pin it: `pip install --user onnx onnxruntime "numpy<2"` and check `python3 -c "import numpy; print(numpy.__version__)"` afterwards. onnx needs `ml_dtypes >= 0.5`.

Inference time on the Pi 4 is not measured yet (T3). On the 4-core laptop, U-Net at N = 10: about 20 ms (M = 1) and 300 ms (M = 32) with all cores. Set `inference_threads` so the control loop's core stays free.
