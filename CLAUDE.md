# TurtleGimbal

Prediction-assisted 3-axis gimbal stabilization on a differential-drive TurtleBot.
Full spec: [ARCHITECTURE.md](ARCHITECTURE.md). Method and equation numbers: [Bravo_Team.md](Bravo_Team.md) (the PDF `../Bravo_Team.pdf` is authoritative).

## System

- **Robot:** Kobuki (TurtleBot 2) with its own Raspberry Pi, ROS2 Humble, driver `kobuki_node` (listens on `/commands/velocity`; publishes `/joint_states`, `/odom`, and its built-in gyro on `/sensors/imu_data(_raw)`). Never modify `kobuki_node` or the firmware. Project nodes on the robot Pi: `base_command`, and optionally `predictor` (`gimbal_bringup/predictor.launch.py`, `src/gimbal_predictor/ROBOT_PI.md`), because the gimbal Pi lacks CPU for predictor + vision.
- **Gimbal Pi** (Raspberry Pi 4, Ubuntu Server, ROS2 Humble): runs the gimbal software (the predictor may run on the robot Pi instead) and normally sends the robot's commands. Wired Ethernet to the robot Pi, chrony time sync.
- **Gimbal:** yaw (outer, base z) → pitch (middle, local y) → roll (inner, local x). `q = [ψ, θ, φ]`.
- **Motors:** DC motors with encoders, velocity mode. Where the velocity PI loop runs is not decided.
- **IMU A:** on the gimbal base, measures base angular velocity ω_gyr, the ground truth for the predictor after bias correction and rotation into the base frame B. Its accelerometer is only used for calibration and the mounting rotation ᴮR_A, not by the predictor. `imu_node` reads it over I2C and publishes `/gimbal/imu_a`; the predictor and `gimbal_control` subscribe. **There is no IMU B** (camera-frame IMU, removed 2026-12-07): the paper calls IMU A just "the IMU" (Paper_changes.md §10); code and topics keep the name `imu_a`.
- **Camera:** USB camera on the camera platform, read by the `vision` node. Image feedback from an AprilTag offset (yaw, pitch), not e_R (Paper_changes.md §12).

## Nodes

| Node | Job | Rules |
|---|---|---|
| `predictor` | Parameter `model` (launch arg `model:=`) selects a folder in `src/gimbal_predictor/models/` (exported by `tools/flow_predictor/export_onnx.py`, see its README) or `none`. With a model: t_k = newest command already covered by IMU A (`covered_command`), context C_k = (last L commands, v from `/odom`, last H `/gimbal/imu_a` samples in B) as in training (`context.py`), eq. (6) rollout from v and the newest IMU A ω_z with the model's Δt, F, τ → rollout on `/gimbal/physical_prediction` (`BaseMotionPrediction`) and rollout + M sampled residuals (eq. 7, d_r = 3) on `/gimbal/prediction` (`BaseMotionCandidates`, stamp t_k). With `none`: rollout only, started from the Kobuki gyro. The acceleration in `BaseMotionPrediction` is not used by the method (Paper_changes.md §6) | Separate process, slower clock, all M samples in one batch, ONNX Runtime on CPU. Subscriptions on a second executor thread, so inference does not stall the inputs. Staleness of `/base_command` by local arrival time. The IMU A context compares gimbal-Pi stamps with t_k (as the training data does), so it needs chrony |
| `gimbal_control` | `feedback_only`: q̇_ff from the live IMU A rate (as `tools/gimbal_can/imu_stab.py`). `prediction_assisted`: weight candidates with the IMU A gyro (eq. 8, log domain), weighted mean at t + T_a,i per joint (eq. 9; optional innovation gain K, default 0; Paper_changes.md §11). q̇ via damped Jacobian pseudo-inverse (eqs. 2, 10), rate limit, integrated into position setpoints (eq. 11) sent over CAN. q̇_fb: image feedback on yaw/pitch from `/gimbal/tag` with the tracking calibration (`vision_feedback.py`), both modes | Own loop thread at `control_period` (optionally pinned). Falls back to the live IMU A rate without a valid prediction. Publishes `/gimbal/control_state` every tick. `dry_run` for tests without motors |
| `vision` | Camera + AprilTag (tag36h11): largest tag's offset from the image centre on `/gimbal/tag` (`TagObservation`), every processed frame, stamped with the exposure time | ≤ 15 fps at 960x540 (= tracking calibration). Own thread; Pi CPU/heat limits the rate |
| `base_command` (robot Pi) | `/cmd_vel` → hold + `request_timeout` → wheel-speed saturation → `/commands/velocity` (driver) and `/base_command` (`TwistStamped`, executed command) at a fixed rate | Only publisher to `/commands/velocity`. Sends zero when requests stop |
| `keyboard`, `excitation` (gimbal Pi, `base_teleop`) | Command sources publishing `/cmd_vel` | Fixed rate; send zero on exit |

u_k = (v_cmd, ω_z,cmd) comes from `/base_command` (`twist.linear.x`, `twist.angular.z`), stamped on the robot Pi. It is used directly, without converting to wheel speeds; eq. (5) is only for turning measured wheel speeds into v, ω_z. Deviations from the paper are listed in [Paper_changes.md](Paper_changes.md).

## Must hold

- Inference never blocks the control loop.
- Prediction horizon F·Δt ≥ predictor period + T_a + `/base_command` latency.
- The robot stops when the command source or the link fails (`base_command` timeout).
- Never run, deploy to, or edit anything on the robot Pi. Hardware tests and deployment are done by the user; write them as checklists (see `src/base_command/README.md`). Local tests that start ROS nodes use `ROS_LOCALHOST_ONLY=1` and a non-default `ROS_DOMAIN_ID`, so they cannot reach the robot.
- Runtime switch between feedback-only and prediction-assisted control (for comparison).
- Log every input, internal signal and output to rosbag2 (MCAP).
- Stop the motors safely if the control loop, an IMU or the motor driver fails.
- Respect joint-angle, velocity and acceleration limits; keep the mechanical range away from cos θ = 0 (Jacobian singularity).

## Workspace

The repo root is the colcon workspace. Packages in `src/` (all `ament_python` except `gimbal_interfaces`, which is `ament_cmake` for the custom messages): `gimbal_interfaces`, `gimbal_predictor`, `gimbal_control`, `gimbal_vision`, `gimbal_bringup` (launch file + `config/gimbal.yaml`), `base_teleop` (command sources + `data_collection.launch.py`), and `base_command` (deployed to and built on the robot Pi). Build with `colcon build`, run with `ros2 launch gimbal_bringup gimbal.launch.py` (`predictor:=false` when the predictor runs on the robot Pi). Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 colcon test` (a `typeguard` plugin in `~/.local` breaks pytest otherwise).

## Stack

Python for predictor, vision and tools. Control loop in Python first, moved to C++ if jitter is too high. Training in PyTorch off the Pi, exported to ONNX.

## Conventions

- Units: rad, rad/s, SI everywhere.
- `ᴬR_B` maps vectors from frame B to frame A. Frames: W (world), B (base), C (camera).
- Values still **TBD** (Δt, T_a, H, F, M, N, r, b, IMU A calibration K / b_a / b_g, hardware models) live in ARCHITECTURE.md §5. Do not invent them; update ARCHITECTURE.md when they are measured or chosen. An exported model fixes its training values of Δt, F, H, L and N in its `model.yaml`.
