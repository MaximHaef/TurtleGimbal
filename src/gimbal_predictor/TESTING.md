# Predictor models: lab test checklist

Tests the trained residual models in the `predictor` node on the gimbal Pi: install, build, inference time, and a live run with the robot and IMU A. It takes about 1–1.5 hours. Everything runs on the **gimbal Pi**; nothing is installed or changed on the robot Pi. Background on the models: [models/README.md](models/README.md).

## Before you start

- [ ] The branch `predictor-onnx-models` is on GitHub (`MaximHaef/TurtleGimbal`). It is not merged yet; ask Maxim if `git fetch` does not find it.
- [ ] You can SSH into the gimbal Pi (Wi-Fi `192.168.50.206`; check with `ip -4 addr` on the Pi if it changed), and it has internet for `pip`.
- [ ] `kobuki_node` and `base_command` started on the robot Pi: if `systemctl status base_command` shows no such unit (the systemd service of `src/base_command/README.md` step 5 is not installed), run `source ~/kobuki_ws/install/setup.bash && ros2 launch base_command base_command.launch.py` in its own terminal. Check on the gimbal Pi: `ros2 topic hz /base_command` shows about 50 Hz. The Ethernet cable between the Pis is plugged in.
- [ ] IMU A is connected to the gimbal Pi (I2C bus 3, address 0x4B).
- [ ] Robot battery charged; enough floor space to drive about 2 m in each direction for the live test.

**Safety:** in the live test the robot drives. Keep a hand near the keyboard: releasing the key stops the robot within about 0.6 s, and killing the keyboard node stops it within 0.5 s. Nothing in this checklist drives the gimbal motors.

## 1. Install and build on the gimbal Pi

The commands assume the workspace is `~/TurtleGimbal`; use the real path if it differs.

- [ ] Get the branch:

    ```bash
    cd ~/TurtleGimbal
    git status            # must be clean; if not, ask before going on
    git fetch origin
    git checkout predictor-onnx-models
    git pull
    ```

- [ ] Install ONNX Runtime with numpy pinned below 2. numpy 2 breaks ROS Humble and scipy, and pip upgrades it if not told otherwise:

    ```bash
    pip install --user onnxruntime "numpy<2"
    python3 -c "import numpy, onnxruntime; print(numpy.__version__, onnxruntime.__version__)"
    ```

    The first number must start with `1.`. If it starts with `2.`, run `pip install --user "numpy<2"` and check again.
- [ ] Build (about 2–3 minutes on the Pi):

    ```bash
    source /opt/ros/humble/setup.bash
    colcon build --packages-select gimbal_interfaces gimbal_predictor gimbal_bringup gimbal_control base_teleop
    source install/setup.bash
    ```

    The build ends with `Summary: 5 packages finished`. Warnings about `setup.py install is deprecated` are normal.
- [ ] Quick checks:

    ```bash
    ls install/gimbal_predictor/share/gimbal_predictor/models
    ros2 interface show gimbal_interfaces/msg/BaseMotionCandidates | head -3
    ros2 run gimbal_predictor bench_models --help | head -3
    ```

    The first command lists `README.md dit dit_mse unet unet_m unet_m_all unet_mse unet_s`; the other two print text without errors.
- [ ] Run the predictor tests (about 1 minute). They load every model with ONNX Runtime:

    ```bash
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test --packages-select gimbal_predictor
    colcon test-result --verbose | tail -3
    ```

    Expected: `0 errors, 0 failures`.

## 2. Benchmark the models on the Pi

The goal is the inference time per model on the real hardware. A model is usable if its **p95 is at most about 70 ms** at the settings used. Laptop numbers suggest `unet_m` at M = 8 is borderline, and that `unet_s` and `unet_mse` fit. Stop all other ROS nodes on the gimbal Pi for steps 1–2.

- [ ] 1. Quick pass over all models (5–10 minutes; the big `unet` and `dit` take seconds per call at M = 32, which is expected):

    ```bash
    ros2 run gimbal_predictor bench_models --samples 1 8 32 --reps 15 --csv ~/bench_all.csv
    ```

- [ ] 2. Only on cores 1–3, as in operation (core 0 is kept for the control loop):

    ```bash
    taskset -c 1-3 ros2 run gimbal_predictor bench_models unet_m unet_s unet_mse --threads 1 2 3 --samples 4 8 16 --csv ~/bench_cores.csv
    ```

- [ ] 3. Heat test, 5 minutes of `unet_m` without pause, with cooling as in normal operation (case and fan as they will be on the robot):

    ```bash
    taskset -c 1-3 ros2 run gimbal_predictor bench_models unet_m --threads 2 --samples 8 --sustain 300
    ```

    Every 10 s it prints the median, the temperature and `throttled=0x...`. Pass: the median does not creep up, the temperature stays below about 80 °C, and `throttled=0x0` throughout. If `vcgencmd` is missing, the throttle field is left out; note the temperature only.
- [ ] 4. Copy the results from step 2 into this table (`median` and `p95` columns of the printout, in ms):

| Model | Threads | M | Median (ms) | p95 (ms) |
| --- | --- | --- | --- | --- |
| unet_m | 1 | 8 | | |
| unet_m | 2 | 8 | | |
| unet_m | 3 | 8 | | |
| unet_m | 2 | 4 | | |
| unet_s | 2 | 8 | | |
| unet_s | 2 | 16 | | |
| unet_mse | 1 | 1 | | |

Heat test: temperature at the end ___ °C, median at the start / end ___ / ___ ms, throttled ___.

## 3. Predictor with live inputs

This runs the predictor on real `/base_command`, `/odom` and IMU A data, first with the robot standing, then driving. Open three SSH terminals on the gimbal Pi; in each, run `cd ~/TurtleGimbal && source install/setup.bash`. Every step uses the parameter file:

```bash
P=install/gimbal_bringup/share/gimbal_bringup/config/gimbal.yaml
```

- [ ] 1. Link and clocks. `chronyc tracking` shows `Leap status: Normal` and `System time` below 0.001 s. `ros2 topic hz /base_command` and `ros2 topic hz /odom` each show about 50 Hz (Ctrl-C after a few seconds). The predictor compares IMU A stamps with the robot's stamps, so a clock offset breaks it.
- [ ] 2. Terminal A, IMU A:

    ```bash
    ros2 run gimbal_control imu_node --ros-args --params-file $P
    ```

    In another terminal, `ros2 topic hz /gimbal/imu_a` shows about 100 Hz. If `imu_node` prints errors or 0 Hz, stop here and note the message.
- [ ] 3. Terminal B, predictor with the default model `unet_m_all`, M = 8, every 50 ms:

    ```bash
    ros2 run gimbal_predictor predictor_node --ros-args -r __node:=predictor --params-file $P -p predictor_period:=0.05 -p num_samples:=8
    ```

    The first line says `model 'unet_m_all' (unet, flow, N 4, M 8)`. A few warnings in the first second (`fewer than 15 commands`) are normal.
- [ ] 4. Terminal C, robot standing still:
    - `ros2 topic hz /gimbal/prediction`: note the rate. 20 Hz means inference fits in 50 ms; a lower rate means it takes longer (terminal B then also warns `inference took ... ms`).
    - `ros2 topic echo /gimbal/prediction --field inference_time`: note typical values (seconds).
    - Terminal B shows no repeating `no context` warning and no `IMU A sample period` warning.
- [ ] 5. Drive. In terminal C start `ros2 run base_teleop keyboard`, and in a fourth terminal run `ros2 topic echo /gimbal/prediction --field initial_state.angular.z`.
    - Turn **left** in place: the value becomes **positive** (about +0.5 rad/s: the keyboard commands 0.8 rad/s and the base reaches about two thirds). Turn right: negative. Standing: near 0 (within about ±0.02). A wrong sign means the IMU mounting is off: stop and report it.
    - Drive forward and back for about 30 s, mixed with turns. Terminal B stays free of repeating warnings, and `/gimbal/prediction` keeps its rate.
- [ ] 6. Stop in this order: keyboard node (robot stops), predictor, `imu_node`.

## 4. Compare models and record a bag

Compare three models on the same driving: `unet_m` (default), `unet_s` (smaller, faster) and `unet_mse` (deterministic). Use `ros2 run`, not `gimbal.launch.py`: the launch file also starts gimbal_control and vision, which do not start yet.

- [ ] 1. Start `imu_node` again in terminal A (as in section 3) and run `mkdir -p ~/bags` once.
- [ ] 2. For each model, in this order: `unet_m`, `unet_s`, `unet_mse`:
    - Terminal B, predictor with that model (replace `MODEL`):

        ```bash
        ros2 run gimbal_predictor predictor_node --ros-args -r __node:=predictor --params-file $P -p predictor_period:=0.05 -p num_samples:=8 -p model:=MODEL
        ```

    - Terminal C, recording:

        ```bash
        ros2 bag record -s mcap -o ~/bags/pred_MODEL_$(date +%Y%m%d_%H%M) /base_command /cmd_vel /odom /sensors/imu_data /gimbal/imu_a /gimbal/imu_a/raw /gimbal/prediction /gimbal/physical_prediction /rosout
        ```

    - Fourth terminal, `ros2 run base_teleop keyboard`. Drive the same pattern each time, about 60 s: 3 s forward, 3 s back, turn left 3 s, turn right 3 s, forward while turning left, then right; repeat once.
    - Stop the keyboard node, then the recording (Ctrl-C), then the predictor.
    - Note the rate of `/gimbal/prediction` and the typical `inference_time` (as in section 3).
- [ ] 3. Physical model only, for reference: the same with `-p model:=none -p horizon_dt:=0.01 -p horizon_steps:=20`. It publishes only `/gimbal/physical_prediction`.
- [ ] 4. Fill in:

| Model | /gimbal/prediction rate (Hz) | Typical inference_time (ms) | Warnings seen | Bag folder |
| --- | --- | --- | --- | --- |
| unet_m | | | | |
| unet_s | | | | |
| unet_mse | | | | |
| none | – | – | | |

## Results to send back

- [ ] Both tables filled in, plus the heat-test line (in a copy of this file or the pull request).
- [ ] `~/bench_all.csv` and `~/bench_cores.csv` from the gimbal Pi.
- [ ] The bag folders in `~/bags/` (about 10–30 MB each), copied to a laptop or USB stick.
- [ ] Any warning or error text from terminal B or A, copied as text, with the step it happened in.

## Troubleshooting

| Message or symptom | Likely cause | What to do |
| --- | --- | --- |
| `No module named 'onnxruntime'` | Not installed for this user | Repeat the `pip install --user` step as the same user that runs ROS |
| numpy import error, or `numpy` prints `2.x` | pip upgraded numpy | `pip install --user "numpy<2"` |
| `parameter 'predictor_period' is not set` (or `num_samples`) | A `-p` argument is missing | Copy the predictor command again in full |
| `no model 'X'` | Typo in the model name, or not built | Names: `unet_m_all`, `unet_m`, `unet_s`, `unet_mse`; rebuild `gimbal_predictor` |
| `no current /base_command` | No commands from the robot Pi | `ros2 topic hz /base_command`; check the cable and that `FASTRTPS_DEFAULT_PROFILES_FILE` is set (`echo $FASTRTPS_DEFAULT_PROFILES_FILE`, see [NETWORK.md](../../NETWORK.md) §3) |
| `no context: fewer than 30 IMU A samples` | `imu_node` not running | Start it (terminal A) and check `ros2 topic hz /gimbal/imu_a` |
| `no context: newest IMU A sample more than 0.03 s before t_k` | Clocks of the two Pis not synced, or IMU A stalled | `chronyc tracking` on both Pis; check the `imu_node` output |
| `IMU A sample period ... ms, model trained with 10.0 ms` | IMU rate changed | `report_interval` of `imu_a` in `gimbal.yaml` must be `0.01` |
| `inference took ... ms, longer than the predictor period` | Model too slow at this M | Note the number; it is a result, not a failure. Try `unet_s` or `-p num_samples:=4` |
| `imu_node` prints `[Errno 6]` or reset messages | IMU A wiring or supply | Check the wires; see [gimbal_control/README.md](../gimbal_control/README.md) (Sensor resets) |
| Robot does not move with the keyboard | `base_command` not running on the robot Pi, or keyboard terminal not focused | Ask Maxim; do not change anything on the robot Pi |
