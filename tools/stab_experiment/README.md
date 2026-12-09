# Stabilisation experiment: feedback_only (A) vs prediction_assisted (B)

Online test of Fig. 3 ("compare configurations"). The robot drives the same 65.6 s rotation-dominant
sequence in every run while `gimbal_control` runs in one of two modes:

| Group | `mode` | ω_ff |
|---|---|---|
| A | `feedback_only` | newest IMU A gyro sample |
| B | `prediction_assisted` | predicted ω̂(t + T_a,i), `innovation_gain` K = 0 (paper eq. 9) |

Visual feedback is off in both groups (q̇_fb = 0, i.e. K_R = 0; `vision_node` is a stub). A camera on the gimbal
records an AprilTag (~1.1–1.2 m away) only as an independent measure of the stabilisation error: the tag's
offset in the image, relative to where it was while the robot stood still, is the camera-orientation error.
Order: A1 B1 A2 B2 A3 B3 (interleaved, so battery, temperature and drift affect both groups alike).

## Settings

- Model `unet_s` (launch `model:=unet_s`). `unet_m_all` is too slow next to `control_node` on the Pi 4
  (11–15 predictions/s, 62–92 % of ticks used a prediction); `unet_s` gives ~20/s and 95–100 % at rest.
- `gimbal.yaml` as committed in this branch: control_period 0.02, actuation_delay [0.039, 0.046, 0.047],
  predictor_period 0.05, num_samples 8, joint_limits [70, 30, 20], and the IMU A mounting re-measured on
  2026-12-08 (`imu_a_mounting.yaml`, bag `bags/mounting_20261208_1626`, `imu_mounting.py --up gyro`; IMU A had
  moved ~7° against the R_BA of `unet_m_all`).
- Camera 1280×720 MJPEG at 30 fps, stored raw (`cam_record.py`, ~1 % CPU). Live tag detection on the Pi
  overloads it (34–49 control overruns per 5 s, 2–5 predictions/s; see
  `bags/stab_ab_202612/20261208_183642_A1_INVALID_cpu_overload`), so tags are detected offline.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `stab_exp_seq.yaml` | gimbal Pi | the base sequence for `base_teleop/excitation` (header lists the blocks) |
| `exp_run.sh A\|B <n>` | gimbal Pi | one run: checks, sets the mode, 12 s warm-up, starts camera + bag, drives, writes `meta.yaml`, `control.log`, copies of `gimbal.yaml` and the sequence |
| `cam_record.py <dir>` | gimbal Pi | raw MJPEG recorder: `frames.mjpg` + `frames.csv` (wall / monotonic time per frame) |
| `home_only.sh` | gimbal Pi | stops the launch, prints temperature and motor voltage, homes the gimbal (`gimbal_home.py`), starts `cam_stream.py` on port 8080 for aiming at the tag |
| `launch_bg.sh` | gimbal Pi | starts `gimbal.launch.py model:=unet_s` in the background, waits for the control loop, prints READY |
| `stoplaunch.sh`, `stopcam.sh` | gimbal Pi | stop the launch (the Pi 4 reaches ~80 °C if it runs between runs) / the camera stream |
| `tag_logger.py --check` | gimbal Pi | prints the live tag offset for 10 s (aiming check only, not during runs) |
| `readvolt.py`, `holdcheck.py` | gimbal Pi | motor supply voltage of IDs 1–3 / enable one motor in place and report position jitter |
| `loadtest2.sh` | gimbal Pi | CPU load test of control + predictor + camera |
| `tags_from_frames.py <run dir>...` | laptop | offline AprilTag detection (OpenCV ArucoDetector, full resolution, sub-pixel corners) → `tags.csv` |

Deploy: copy this folder to `~/exp` on the gimbal Pi (scripts use `$HOME/exp`).

## Procedure per run

1. Robot on the floor marks, 12 V on, launch stopped.
2. `home_only.sh` (homes the gimbal; motors move), then aim the robot so the tag is near the image centre
   (http://<gimbal Pi>:8080).
3. `stopcam.sh`, `tag_logger.py --check`, `launch_bg.sh` → READY.
4. `exp_run.sh A 1` (or B, run number). Do not touch the robot. Any key stops it.
5. `stoplaunch.sh` to let the Pi cool down.

Results: `bags/stab_ab_202612/<run>/` (bag in Git LFS, `cam/frames.csv`, `tags.csv`, `control.log`, `meta.yaml`).
The raw videos (~400 MB per run) are not in the repository.

## Known issues

- With K = 0, B integrates small prediction biases in roll and pitch: in B1 the roll setpoint drifted to
  +14.7° and pitch to −7.5° over the run (A1: +2.9°, −0.3°). Visual feedback (or K > 0) would correct this.
- The Kobuki turns asymmetrically (~−5° heading per turn block), so the yaw setpoint ends 20–30° off zero.
- At 6.8 V supply the roll motor oscillates; check `readvolt.py` (normal 11.1–11.9 V) before a session.
