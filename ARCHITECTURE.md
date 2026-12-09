# TurtleGimbal: System Architecture and Requirements

Implementation of prediction-assisted three-axis gimbal stabilization on a TurtleBot, following the method in `../Bravo_Team.pdf`. Equation numbers below refer to that paper. Where this implementation deviates from the paper, the deviation is listed in [Paper_changes.md](Paper_changes.md).

Values marked **TBD** are not decided yet. Fill them in as they are measured or chosen.

## 1. Overview

A three-axis gimbal (yaw, pitch, roll) is mounted on a differential-drive TurtleBot. A Raspberry Pi 4 Model B on the robot runs the gimbal software. It receives the robot's velocity commands over ROS2 and uses them to predict the base's angular velocity before the motion happens. The predicted angular velocity is turned into feedforward joint-rate commands. Visual and IMU feedback correct what the prediction misses. As in the paper, only the angular velocity is predicted; an earlier acceleration and torque-feedforward extension was dropped (Paper_changes.md §6).

The robot base is a Kobuki (TurtleBot 2). Its velocity command is the body velocity u_k = (v_cmd, ω_z,cmd), not wheel speeds (Sec. 4.1). Commands are normally sent from the gimbal Pi. A relay node on the robot Pi forwards them to the driver and echoes back the command actually executed, with a timestamp, so the predictor works whichever machine sends the commands. The Kobuki has a built-in gyro, but the method uses the gimbal's own IMUs: IMU A on the gimbal base and IMU B in the camera frame. The gimbal Pi reads both directly.

```
┌──────────── Robot Pi (Kobuki, ROS2) ──────────────────────────────────┐
│ /cmd_vel ──► base_command ──/commands/velocity──► kobuki_node ──► base │
│   ▲            │ (hold, timeout, saturate,      /joint_states, /odom,  │
│   │            │  fixed rate)                   /sensors/imu_data      │
└───┼────────────┼───────────────────────────────────────────────────────┘
    │            │ /base_command (TwistStamped, executed u_k)
    │            │ Ethernet (wired), same ROS2 distro, chrony time sync
┌───┼────────────▼────── Gimbal Pi 4 (Ubuntu + ROS2) ────────────────────┐
│ base_teleop: keyboard / excitation (or any other command source)      │
│                                                                       │
│  ┌─ predictor node (separate process, slow clock) ──────────────────┐ │
│  │ context C_k = (u_{k-L+1:k}, v_k, ω_{k-H+1:k})                    │ │
│  │ physics rollout (4)–(6) + flow-matching residuals (7)            │ │
│  │ → M candidate trajectories X̂_k with timestamp t_k                │ │
│  └───────────────┬──────────────────────────────────────────────────┘ │
│                  │ /gimbal/prediction                                 │
│  ┌───────────────▼─ gimbal_control node (real-time thread, Δt) ─────┐ │
│  │ IMU A (gyro) ───────► proposal weights (8)                       │ │
│  │                      weighted mean at t + T_a (9)                │ │
│  │ IMU A rate, tag ────► q̇_ff, q̇_fb, Limit (10) ──► motor driver    │ │
│  │ publishes internal signals for logging                           │ │
│  └───────────────▲──────────────────────────────────────────────────┘ │
│                  │ /gimbal/tag (AprilTag offset + exposure stamp)     │
│  ┌───────────────┴─ vision node (camera + AprilTag) ────────────────┐ │
│  └──────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────┘
```

## 2. Hardware

| Component | Choice | Notes |
|---|---|---|
| Robot base | Kobuki (TurtleBot 2) with its own Raspberry Pi (Pi 4 Model B Rev 1.5, 4 GB, 64-bit, checked 2026-12-09) | ROS2 Humble, `kobuki_ros` driver (`kobuki_core` 1.4.1). The firmware runs the wheel velocity loops |
| Gimbal computer | Raspberry Pi 4 Model B, RAM **TBD** | 4 GB or more recommended |
| Gimbal | 3 axes: yaw (outer), pitch (middle), roll (inner) | Axis order must be verified on the hardware (Sec. II-A) |
| Gimbal motors | DC motors with encoders, model **TBD** | Driven in velocity mode. The motor-level PI velocity loop needs encoder feedback; where it runs (motor driver or Pi) is **TBD** |
| IMU A | On the gimbal base. CEVA/Bosch **BNO08x** (board labelled HW-921 / GY-BNO055, but the chip is a BNO08x: SHTP protocol, address 0x4B). Software I2C bus 3 (`i2c-gpio` overlay, SDA GPIO23 / pin 16, SCL GPIO24 / pin 18), 3.3 V | Measures base angular velocity ω_gyr. Read by the gimbal Pi. Software I2C because the BNO08x stretches the clock, which the Pi's hardware I2C handles badly. PS0/PS1 are not broken out, so the board is I2C-only. INT not wired yet (data-ready; worth wiring for the control loop) |
| IMU B | **Removed** (2026-12-07) | The gimbal has one IMU, IMU A; the paper calls it just "the IMU" (Paper_changes.md §10). Camera motion is evaluated with the camera image and the IMU A + encoder estimate |
| Camera | USB or Pi Camera Module, **TBD** | Used for visual orientation feedback |
| Link to TurtleBot | Short Ethernet cable | Not Wi-Fi |
| Power | 5 V / 3 A from robot battery via buck converter | Separate supply for the gimbal motors |
| Cooling | Heatsink and fan on the Pi | The Pi slows itself down around 80 °C |

## 3. Software Platform

- **OS:** Ubuntu Server, version matching the TurtleBot's ROS2 distro (22.04 for Humble, 24.04 for Jazzy). No desktop.
- **Middleware:** ROS2, same distro as the TurtleBot (`ros-<distro>-ros-base`).
- **Languages:** Python for the predictor, vision and tooling. The control loop starts in Python and moves to C++ if timing requirements are not met.
- **Inference:** PyTorch for training (off the Pi), ONNX Runtime on the CPU of the Pi.
- **Logging:** rosbag2 (MCAP storage), viewable in Foxglove or PlotJuggler.

## 4. Components

### 4.1 Robot base interface

#### Topics

| Topic | Type | Use |
|---|---|---|
| `/cmd_vel` | `Twist` | Command requests from any source (gimbal Pi teleop/excitation, later navigation or another machine). Only `base_command` subscribes |
| `/commands/velocity` | `Twist` | `base_command` → `kobuki_node`. No other node publishes here |
| `/base_command` | `TwistStamped` | **Input u_k** = (v_cmd, ω_z,cmd) = (`twist.linear.x`, `twist.angular.z`), in m/s and rad/s: the command actually sent to the driver (after timeout and saturation), stamped on the robot Pi when it was sent. Used directly; no conversion to wheel speeds |
| `/joint_states` | `JointState` | Measured wheel speeds. Converted to measured v and ω_z with r and b (eq. 5) for system identification and residual targets |
| `/odom` | `Odometry` | Logging, evaluation |
| `/debug/raw_control_command` | `Int16MultiArray` | The (speed [mm/s], radius [mm]) pair actually sent to the firmware. Logging; checks for saturation |
| `/sensors/imu_data`, `/sensors/imu_data_raw` | `Imu` | Kobuki gyro (yaw rate; raw 3-axis). Logging; possible reference or extra context |

All inertial data used by the controller comes from the gimbal IMU, IMU A (Sec. 4.3).

#### How the Kobuki executes a command

- `kobuki_core` converts (v_cmd, ω_z,cmd) into (speed, radius), the only drive command of the Kobuki protocol. Speed is the outer-wheel speed; radius is an int16 in mm, so |radius| ≤ 32.767 m, and |radius| ≤ 1 mm becomes a turn in place.
- The firmware limits wheel speed (about 0.7 m/s, to be verified). An over-limit command is scaled down along the same radius, so both v and ω_z come out smaller than commanded. `base_command` applies the same limit before sending, so `/base_command` already contains the scaled command.
- `kobuki_node` zeroes the command if no message arrives for `cmd_vel_timeout_sec` (0.6 s).

#### base_command node (robot Pi, package `base_command`)

The only project node on the robot Pi besides the predictor, when the predictor runs there (§4.2). `kobuki_node` and the firmware are not modified.

- Subscribes to `/cmd_vel` and holds the latest request.
- Every 1/`publish_rate` s: uses the held request, or zero if none arrived within `request_timeout` (the robot stops if the source or the network fails), applies the wheel-speed limit, and publishes the result to `/commands/velocity` and, stamped, to `/base_command`.
- Sends zero on shutdown.
- Started with `kobuki_node` by `base_command.launch.py`, optionally at boot as a systemd service. Deployment and hardware checklist: `src/base_command/README.md`.

#### Command sources (gimbal Pi, package `base_teleop`)

- `keyboard`: hold-to-drive keyboard teleop, publishes `/cmd_vel` at a fixed rate.
- `excitation`: plays a YAML sequence of (duration, v, w) segments on `/cmd_vel` for data collection (F9), publishes the active segment index on `/excitation/segment`, sends zero at the end and on Ctrl-C.
- `data_collection.launch.py`: excitation + `ros2 bag record` (MCAP), optionally with the gimbal nodes.

Any other machine can drive the robot by publishing `/cmd_vel`; only one source should publish at a time.

### 4.2 Predictor node

- Runs in its own process, so that inference never blocks the control loop.
- **Where:** on the gimbal Pi (`gimbal.launch.py`), or on the robot Pi when the gimbal Pi has too little CPU for the predictor and vision together (2026-12-09): `gimbal_bringup/predictor.launch.py` there (1 ONNX Runtime thread, `nice 10`, optional fixed cores, so `base_command`'s stop keeps its timing) and `gimbal.launch.py predictor:=false` on the gimbal Pi. `/base_command` and `/odom` are then local, IMU A crosses the cable. Deployment and load test: `src/gimbal_predictor/ROBOT_PI.md`.
- Subscribes to `/base_command` and builds the context C_k from the last L commands u = (v_cmd, ω_z,cmd), the odometry speed v at t_k, and the last H IMU A gyro samples ω, calibrated and rotated into the base frame B (Paper_changes.md §7; normalization is inside the network module). A command older than `command_timeout` is not used; the predictor then publishes no prediction and gimbal_control falls back to feedback-only.
- Rolls out the physical model and adds residuals sampled by flow matching (eq. 7, N Euler steps). The residual covers the angular velocity ω only (d_r = 3), as in the paper. The physical model is eq. (6) driven directly by u_k. The wheel-speed limit is already applied by `base_command`, and eq. (5) is not used here. Time constants τ_v and τ_ω.
- **Physical model (implemented, `physical_model.py`):**
  - **Start state:** v from `/odom` and ω_z from the Kobuki gyro (`/sensors/imu_data`), each the newest sample at or before the command stamp t_k (at most `state_timeout` older).
  - **Rollout:** eq. (6) solved exactly with u_k held, for F samples at t_k + j·Δt.
  - **Output** on `/gimbal/physical_prediction` (`gimbal_interfaces/BaseMotionPrediction`, stamp t_k), in the base frame:
    - angular velocity [0, 0, ω_z]
    - translational acceleration [dv/dt, v·ω_z, 0] (forward + centripetal, without gravity); not used by the method, `BaseMotionPrediction.linear_acceleration`
  - **With a model,** ω_z(t_k) is the newest IMU A gyro sample (in B), as in training, not the Kobuki gyro, which lags IMU A by 40–50 ms (Paper_changes.md §7), and Δt, F, τ_v, τ_ω and the timeouts come from the model.
  - **t_k with a model:** the newest command that IMU A already covers (stamp ≤ newest IMU A stamp + one IMU period), not simply the newest command, so the context is complete wherever the predictor runs (Paper_changes.md §7).
  - **Clocks:** all inputs are stamped on the robot Pi and only compared with each other. Whether the command is current is judged by its arrival time at the predictor, so a clock offset between the Pis does not stop the predictor.
  - **Parameters** in `gimbal.yaml`: `tau_v`, `tau_omega` (measured); `horizon_dt` (= Δt) and `horizon_steps` (= F) are TBD, and the node does not start without them.
- **Model selection (implemented):** parameter `model` in `gimbal.yaml` or `ros2 launch gimbal_bringup gimbal.launch.py model:=<name>`: a folder in `src/gimbal_predictor/models/` (`model.onnx` + `model.yaml` with the training settings, written by `tools/flow_predictor/export_onnx.py`), a path to such a folder, or `none` (physical model only). Shipped: `unet_m_all` (default; floor + chopsticks data), `unet_s_all` (same data, 0.45× the compute; used with the predictor on the robot Pi), `unet_m` (floor only), `unet_s` (small flow U-Nets, N = 4, sized for the Pi 4), `unet_mse`, `dit_mse` (deterministic, M = 1), and the large flow models `unet`, `dit` (N = 10, too slow for the Pi 4). Inference time on the Pi: `ros2 run gimbal_predictor bench_models` (checklist in the models README). Details and conditions (clock sync, IMU A rate, calibration, mounting): `src/gimbal_predictor/models/README.md`.
- **Context (implemented, `context.py`):** the same vector as `make_windows` (checked by `tools/flow_predictor/test_export.py`), rejected with the same gap and timeout limits. IMU A (gimbal-Pi stamps) is compared with t_k (robot-Pi stamp), as in the training data, so the Pis must be synced (T5).
- Runs all M samples as one batch (ONNX Runtime, CPU, `inference_threads`). The subscriptions run on a second executor thread, so a slow inference does not stall the inputs.
- Publishes the M candidate trajectories X̂_k (rollout + residuals) on `/gimbal/prediction` (`gimbal_interfaces/BaseMotionCandidates`, flat M·F·3 array) with the timestamp of step k, plus the inference time.
- Runs slower than the control loop. The horizon covers the time until the next inference plus T_a.

### 4.3 gimbal_control node

- Runs a fixed-rate loop with period Δt in a real-time thread pinned to a reserved CPU core.
- Takes IMU A (gimbal base) from `/gimbal/imu_a`, published by `imu_node`, which owns the sensor (the predictor uses the same topic; a local topic adds far less than one sample period). There is no IMU B (Paper_changes.md §10). `gimbal_control/imu.py`: `ImuReader` polls the sensor in a background thread so a slow read never blocks the loop; `open_bno08x()` is the IMU A driver (gyro + accelerometer). `imu_node` publishes it for the control loop, the predictor and data collection (`sensor_msgs/Imu`, angular velocity and linear acceleration incl. gravity, no orientation, sensor frame `imu_a`): `/gimbal/imu_a` with the static calibration applied, `/gimbal/imu_a/raw` with the sensor reports, so bags can be calibrated again later. Never run both on the same sensor. Tested on the Pi: gyro reports at 100 and 200 Hz arrive at the requested rate without read errors; at 250 Hz and above the stream stalls silently (no errors, the watchdog catches it), so 200 Hz is the current limit for IMU A. Static calibration of IMU A (`imu_calibrate`, `imu_calibration.py`, see `src/gimbal_control/README.md`): accelerometer matrix K (upper triangular) and bias fitted to ‖a‖ = g over still poses, gyro bias = mean at rest; `imu_node` applies it when `calibration_file` is set.
- **IMU A ground truth:** the gyro is the ground truth for the weights (eq. 8), the context and the residual training targets. Before use, each sample is corrected with the gyro bias b_g and rotated into B with the mounting rotation ᴮR_A (§5.3). The accelerometer is not used by the predictor or the controller; it is recorded for the static calibration and for estimating ᴮR_A (gravity direction). Keep the BNO08x configuration (reports, dynamic calibration on/off) the same for calibration, data collection and operation.
- **Implemented** (`control_node.py`, control law in `controller.py`, `lookahead.py`, `motors.py`; `src/gimbal_control/README.md`):
- Updates the proposal weights of the newest prediction with each IMU A gyro sample (eq. 8, log domain), including samples that arrived before the prediction.
- `feedback_only`: feedforward from the live IMU A rate, q̇_ff = −J#_λ ω_gyr(t_s) (what `tools/gimbal_can/imu_stab.py` does). `prediction_assisted`: the weighted mean at t + T_a,i per joint (eq. 9, Paper_changes.md §11), with the live rate as fallback while the prediction does not cover t + T_a,i. Optional innovation gain K (default 0 = eq. 9).
- Computes the joint rates with the damped pseudo-inverse of the Jacobian (eqs. 2, 10), limits rate (and acceleration, optional), integrates them into position setpoints within the joint limits and within e_max of the measured angles (eq. 11), and sends them over CAN.
- q̇_fb: image feedback on yaw and pitch from the AprilTag offset on `/gimbal/tag` (`vision_feedback.py`, ported unchanged from `tools/gimbal_can/imu_stab.py`; Paper_changes.md §12), in both modes, with the tracking calibration J (`tag_calibration_file`). Roll gets no feedback.
- Publishes every tick on `/gimbal/control_state` (`GimbalControlState`): ω_gyr, ω̂, the ω fed forward per joint, q, q_ref, q̇_imu, q̇_ff, q̇_fb, q̇_cmd, prediction age, effective sample size, compute and CAN time.
- Safe stop: on a CAN or follow-error fault the loop stops and the motors hold their last setpoint; IMU A stale → all joints hold.

### 4.4 Vision node

- **Implemented** (`gimbal_vision`, ported from `tools/gimbal_can/gimbal_web.py`; `src/gimbal_vision/README.md`): reads the USB camera itself (V4L2, MJPG 1280x720, found by name), processes at most 15 fps at 960x540 (the size the tracking calibration was measured at), finds tag36h11 AprilTags on a half-size image and publishes the largest one on `/gimbal/tag` (`TagObservation`: offset from the image centre in px, corners), also for frames without a tag. Stamp = grab time − 50 ms (exposure).
- Not the paper's e_R: the feedback is image-based on the tag offset, yaw and pitch only (Paper_changes.md §12). The tag must be fixed in the scene; translation of the camera shows up as an offset that the feedback also removes.
- Optional annotated JPEG on `/gimbal/camera/annotated/compressed` (`publish_image`) for viewing.

### 4.5 Offline tools (not on the Pi)

- Extract training data from rosbags: contexts C^(i) and residual trajectories R^(i) relative to the physical model, for the IMU A angular velocity ω in B (`tools/flow_predictor/dataset.py`, from the CSV files of `export_bag.py`).
- Calibrate IMU A: static accelerometer/gyro calibration (`imu_calibrate`, `src/gimbal_control/README.md`), then the mounting rotation ᴮR_A from the recorded runs (`tools/flow_predictor/imu_mounting.py`).
- Identify τ_v and τ_ω (and the base dead time T_d) from step responses: `tools/sysid/fit_base_dynamics.py` fits a first-order-plus-dead-time model to `/base_command` against the Kobuki gyro (ω_z) and wheel odometry (v). Sequence `base_teleop/config/sysid_steps.yaml`; procedure in `tools/sysid/README.md`.
- Training-data runs (F9), run from the gimbal Pi (IMU A, excitation and recording there; only the relay on the robot Pi; chrony must sync the Pis because IMU A and the robot topics are stamped on different clocks): `tools/excitation/make_sequence.py` generates the excitation sequence (designed blocks + random segments, commanded path kept inside the free area, wheel speed below 0.9 × limit); `tools/excitation/check_bag.py` checks each bag right after recording. Procedure in `tools/excitation/README.md`.
- Measure the Kobuki wheel-speed limit.
- Train the flow-matching model (`tools/flow_predictor/train.py`) and export it to ONNX (`tools/flow_predictor/export_onnx.py` → `src/gimbal_predictor/models/`).
- Evaluate prediction error (`tools/flow_predictor/evaluate.py`) and compare controller configurations.

## 5. Requirements

### 5.1 Functional

| ID | Requirement |
|---|---|
| F1 | Drive the base from the gimbal Pi (or any other ROS2 machine) and receive the executed command, stamped, on the gimbal Pi. The Kobuki driver and firmware are not modified; the only project nodes on the robot Pi are `base_command` and, optionally, the predictor (§4.2). |
| F2 | Read the angular velocity of IMU A (gimbal base) on the gimbal Pi at the control rate. (IMU B was removed, Paper_changes.md §10.) |
| F3 | Predict the base angular velocity over a horizon of F steps, as M candidate trajectories (physical model plus learned residual). |
| F4 | Weight the candidates with the IMU A gyro (eq. 8) and provide the weighted prediction at t + T_a (eq. 9). |
| F5 | Compute feedforward and feedback joint-rate commands (eq. 10) and send the limited command to the motors. |
| F6 | Compute the visual error and use it as feedback. Implemented as the AprilTag offset (Paper_changes.md §12). |
| F7 | Switch at runtime between feedback-only and prediction-assisted control, so the two can be compared. |
| F8 | Record all inputs, internal signals and outputs with timestamps in a rosbag. |
| F9 | Support a data-collection mode that runs excitation trajectories and records training data. |
| F10 | Stop the gimbal motors safely when the control loop, IMU A or the motor driver fail. |

### 5.2 Timing and performance

| ID | Requirement | Value |
|---|---|---|
| T1 | Control period Δt | **TBD** |
| T2 | Control-loop jitter | Small compared to Δt; target **TBD** |
| T3 | Predictor inference time (M samples, N steps) | Shorter than the predictor period; checked offline before integration (Fig. 3) |
| T4 | Prediction horizon F·Δt | At least the predictor period + T_a + one-way latency of `/base_command` |
| T5 | Clock offset between the TurtleBot and the gimbal Pi | Below 1 ms (chrony) |
| T6 | Latency of `/base_command` from robot Pi to gimbal Pi | Measured (receive time − header stamp); much smaller than the motor time constants of the base |
| T7 | Actuation delay T_a | Measured after tuning the motor PI gains (Fig. 3) |
| T8 | CPU temperature during operation | Below the throttling threshold |
| T9 | Rate of `/commands/velocity` and `/base_command` | `publish_rate`, 50 Hz (design choice) |
| T10 | Robot stops after the command source or the link fails | Within `request_timeout`, 0.5 s (design choice, below `kobuki_node`'s 0.6 s) |

### 5.3 Parameters to identify (Table II)

| Parameter | Symbol | Value | Source |
|---|---|---|---|
| Wheel radius | r | 0.035 m (to verify) | Kobuki specification. Only for converting `/joint_states` |
| Track width | b | 0.230 m (to verify) | Kobuki specification. Only for converting `/joint_states` and the wheel-speed limit (`base_command` parameter `track_width`) |
| Wheel-speed limit | v_max | about 0.7 m/s (to verify) | Kobuki firmware; measured (`base_command` parameter `wheel_speed_limit`) |
| Speed time constant | τ_v | 94 ms | Step response, `tools/sysid`, run `sysid_20260314_0116` (one run, gimbal mounted). First-order fit (R² 0.96); gain K = 0.74, T_d ≈ 0 |
| Yaw-rate time constant | τ_ω | 120 ms | Step response, same run. First-order fit (R² 0.94); gain K = 0.66, T_d = 38 ms |
| Base dead time (command → motion) | T_d | 38 ms (yaw), 0 ms (forward) | Same fit. Not in eq. (6); the physical model keeps K = 1 and T_d = 0, and the learned residual covers the rest (see note below) |
| IMU A mounting rotation | ᴮR_A | **To measure again** | IMU A moved on 2026-12-05 when its wiring was re-seated: the gyro turn axis is 3.9° (chopsticks runs before) and 6.7° (after) from the floor runs of 11-30 / 12-01. One R_BA per group in `tools/flow_predictor/imu_a_mountings.yaml` (`imu_mounting.py --up gyro`: up from the gyro turn axis, forward from the accelerometer; runs within a group agree to 0.6°). Fix IMU A firmly, record a short flat-floor run with turns, and pass the new R_BA to the predictor with `mounting_file` |
| IMU A calibration | K, b_a, b_g | **TBD** | `imu_calibrate`. b_g corrects the gyro; K, b_a are for the gravity direction in the ᴮR_A estimate |
| Control period | Δt | **TBD** | Design choice. Training setting: 10 ms; `imu_stab` ran at 20 ms on the hardware |
| Actuation delay | T_a | **TBD**, per joint | Measured from setpoint to joint motion: `tools/gimbal_can/actuation_delay.py` on `imu_stab` CSVs or `gimbal_control` bags (`actuation_delay` in `gimbal.yaml`). For reference, base motion → joint motion in `imu_stab`: 60 ms yaw, 40 ms pitch/roll (includes IMU sample age and loop period) |
| Proposal weighting | p_0, p_1, Σ_gyr | 0.01 (rad/s)², 0, (1.1, 0.7, 1.0)·10⁻³ rad/s std | `replay_weighting.py --tune` on `unet_m_all` (gimbal_floor_s5; chopsticks_random_s5 chose p_0 0.03); Σ_gyr = IMU A at rest in the test runs |
| Innovation gain | K | 0 | Replay (Paper_changes.md §11): best K ≈ 0 for T_a ≥ 40 ms, ≈ 0.6 only at 20 ms. Real-timing dry run: K ≈ 0 for yaw and robot roll, ≈ 0.85 for robot pitch (y_B): to test on the hardware |
| Setpoint lead limit | e_max | 10° | Design choice (eq. 11 anti-windup); follow error stayed below 5° in `imu_stab`. The loop stops at 15° |
| History length | H | **TBD** | Design choice. Training setting: 30 |
| Command history length | L | **TBD** | Design choice (Paper_changes.md §7). Training setting: 15 messages |
| Prediction horizon | F | **TBD** | From T4. Training setting: 20 |
| Trajectory samples | M | **TBD** | Limited by Pi 4 compute. `num_samples` in `gimbal.yaml`. Offline replay: M = 8 is nearly as good as 32. Laptop, 1 thread, M = 8, N = 4: `unet_m` 8.9 ms, `unet_s` 4.3 ms. Robot Pi (Pi 4, 1.8 GHz, 2026-12-09), `unet_m_all`, N = 4, median / p95: 1 thread M = 4 23.6 / 28.2 ms, M = 8 40.5 / 44.3 ms; 2 threads M = 4 20.9 / 24.6 ms, M = 8 33.9 / 38.5 ms. Sustained 1 thread M = 8 (2.7 min, back-to-back): median 38–42 ms, spikes to 62 ms, temperature 68 → 78 °C and still rising without a fan (T8) |
| Flow integration steps | N | **TBD** | Limited by Pi 4 compute. Fixed in the exported graph: `unet_m`, `unet_s` use N = 4, `unet`, `dit` N = 10. N = 4 is nearly as good as 10 in the offline evaluation |

**Note on the base fit (`tools/sysid`):** The Kobuki is only roughly first-order. The values above are a compromise over all steps. What the learned residual has to cover:
- **Speed shortfall:** the base reaches only 65–80% of the commanded speed, less at low wheel speeds (46% at 0.035 m/s). The wheel encoders and the gyro agree, so this is real.
- **Starts vs. stops:** starts have ~130 ms (forward) / ~190 ms (yaw) dead time followed by a jump with overshoot; stops react within ~20–60 ms.
- **Jolts:** at starts and stops, yaw-rate spikes reach up to 1.5× the final value.

Repeat the run with a full battery before relying on the numbers.

## 6. Constraints and Risks

- **Compute:** The Pi 4 limits the size of the flow-matching network and M × N. Measure inference time early.
- **ROS2 distro:** Communication between different ROS2 distros is not officially supported. Both machines must run the same distro.
- **Network:** Wi-Fi gives latency spikes and discovery problems with DDS. Use the wired link. Both Pis need the same `ROS_DOMAIN_ID` (robot Pi: default 0). Setup (static cable addresses, chrony, Fast DDS restricted to the cable, laptop access): [NETWORK.md](NETWORK.md).
- **Python timing:** The global interpreter lock (GIL) and garbage collection can cause jitter. Keep inference in a separate process; move the control loop to C++ if T2 is not met.
- **Jacobian singularity:** The Jacobian is singular at cos θ = 0. Damping limits command amplification, but the mechanical range should stay away from it.
- **Translation:** Rotational compensation does not remove image motion caused by translation and scene depth.
- **Command saturation:** Commands beyond the Kobuki wheel-speed limit are scaled down by the firmware. If `wheel_speed_limit` in `base_command` is wrong, `/base_command` no longer matches what the base executes and the prediction is off. Keep commands within the limit where possible.

## 7. Open Questions

- Use the Kobuki gyro (`/sensors/imu_data_raw`) as extra context or as a reference for IMU A?
- Would the IMU A accelerometer history help as extra context (e.g. bumps on uneven ground)? It is left out for now (Paper_changes.md §7).
- Which DC motors, encoders and motor driver? Does the driver close the velocity loop itself, or must the Pi do it?
- Which camera?
- How much RAM does the Pi 4 have?
