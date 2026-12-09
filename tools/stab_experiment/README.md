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

## Series

Every run of a series uses the same model and predictor location, so A and B are compared under the
same conditions. Runs of different series are not mixed in one comparison.

| Series | Runs | Predictor | Model | Folder (Pi / repo) |
|---|---|---|---|---|
| `stab_ab1` | 2026-12-08/09: A1, B1 (stopped) | gimbal Pi | `unet_s` | `~/exp/runs` / `bags/stab_ab_202612/` |
| `stab_ab2` | from 2026-12-09, planned A1 B1 … A3 B3 | robot Pi | `unet_s_all` | `~/exp/stab_ab2` / `bags/stab_ab2/` |

- **Series 1** used `unet_s` because `unet_m_all` was too slow next to `control_node` on the gimbal Pi
  (11–15 predictions/s, 62–92 % of ticks used a prediction); `unet_s` gave ~20/s and 95–100 % at rest.
- **Series 2** moves the predictor to the robot Pi (`src/gimbal_predictor/ROBOT_PI.md`), which frees the
  gimbal Pi, with `unet_s_all`: the small U-Net (0.13 M) trained on the same floor + chopsticks data as
  `unet_m_all`. Yaw RMSE at T_a = 50 ms equal to `unet_m_all` (floor s5 0.049, chopsticks s5 0.071; 3–5 %
  worse only at T_a = 20 ms), at 0.45× its compute. `unet_m_all` was tried first and does not fit on the
  robot Pi in the node (2026-12-09): inference 50–66 ms instead of the 42 ms of the benchmark, IMU A queued
  100–200 ms behind the commands, ~9 predictions/s.
- The predictor gets two cores (`threads:=1 cpus:=2,3`): on one core its input thread fell behind and dropped
  `/base_command` messages (`no context: command gap`, 2026-12-09). The robot Pi needs a heatsink + fan
  (78 °C after 2.7 min with `unet_m_all` without one) and a passed ROBOT_PI.md section 3. The scripts'
  defaults are series 2; `meta.yaml` records `series`, `predictor_host` and the predictor's parameters.

## Settings (both series)

- `gimbal.yaml` as committed in this branch: control_period 0.02, actuation_delay [0.039, 0.046, 0.047],
  predictor_period 0.05, num_samples 8, joint_limits [70, 30, 20], and the IMU A mounting re-measured on
  2026-12-08 (`imu_a_mounting.yaml`, bag `bags/mounting_20261208_1626`, `imu_mounting.py --up gyro`; IMU A had
  moved ~7° against the R_BA of `unet_m_all`).
- Camera 1280×720 MJPEG at 30 fps, stored raw (`cam_record.py`, ~1 % CPU). Live tag detection on the Pi
  overloads it (34–49 control overruns per 5 s, 2–5 predictions/s; see
  `bags/stab_ab_202612/20261208_183642_A1_INVALID_cpu_overload`), so tags are detected offline.

## Files

All scripts run on the gimbal Pi from the repo (`~/TurtleGimbal/tools/stab_experiment`), on the commit
built in `~/TurtleGimbal/install`. Results go to `~/exp/runs` (`RUNS`). Nothing is copied to `~/exp` any
more; the old copies there are not used. The scripts never touch the robot Pi.

| File | Where it runs | What it does |
|---|---|---|
| `common.sh` | (sourced) | settings `SERIES`, `MODEL`, `PREDICTOR` (robot / local), `RUNS` (defaults: series 2) and the shared checks |
| `stab_exp_seq.yaml` | gimbal Pi | the base sequence for `base_teleop/excitation` (header lists the blocks) |
| `home_only.sh` | gimbal Pi | stops the camera stream and the launch, prints temperature and motor voltage, homes the gimbal (`gimbal_home.py`; motors move), starts `cam_stream.py` on port 8080 for aiming at the tag |
| `exp_prep.sh` | gimbal Pi | before each run: stops camera stream and launch, homes the gimbal, then `launch_bg.sh` |
| `launch_bg.sh` | gimbal Pi | starts `gimbal.launch.py model:=$MODEL` (+ `predictor:=false` with `PREDICTOR=robot`) in the background (`/tmp/gimbal_launch.log`), waits for the control loop, checks `/base_command` (rate and clock offset), the predictor (one, in the right place, model `MODEL`) and ≥ 15 predictions/s, prints READY |
| `exp_run.sh A\|B <n>` | gimbal Pi | one run: the same checks, sets the mode, 12 s warm-up, starts camera + bag, drives, writes `meta.yaml` (incl. predictor host and parameters), `control.log`, copies of `gimbal.yaml` and the sequence |
| `cam_record.py <dir>` | gimbal Pi | raw MJPEG recorder: `frames.mjpg` + `frames.csv` (wall / monotonic time per frame) |
| `stoplaunch.sh`, `stopcam.sh` | gimbal Pi | stop the launch (the Pi 4 reaches ~80 °C if it runs between runs) / the camera stream. A predictor on the robot Pi keeps running and idles |
| `loadtest.sh` | gimbal Pi | CPU check without driving: control summaries and prediction rate, alone and with camera recorder + bag |
| `tag_logger.py --check` | gimbal Pi | prints the live tag offset for 10 s (aiming check only, not during runs) |
| `readvolt.py`, `holdcheck.py` | gimbal Pi | motor supply voltage of IDs 1–3 / enable one motor in place and report position jitter |
| `tags_from_frames.py <run dir>...` | laptop | offline AprilTag detection (OpenCV ArucoDetector, full resolution, sub-pixel corners) → `tags.csv` |

## Procedure per session

1. Robot Pi has its heatsink + fan, and ROBOT_PI.md section 3 passed with it (5 min sustained, below ~75 °C,
   `throttled=0x0`, stop tests). Only once, not every session.
2. Gimbal Pi: `cd ~/TurtleGimbal`, `git status` clean and on the commit to use, `colcon build`. Same commit
   built on the robot Pi (`src/gimbal_predictor/ROBOT_PI.md`, message checksums).
3. Robot Pi, by hand, one terminal each (no systemd service):
   `ros2 launch base_command base_command.launch.py` and
   `ros2 launch gimbal_bringup predictor.launch.py model:=unet_s_all threads:=1 cpus:=2,3`.
   The predictor warns `no context` until the gimbal Pi's launch publishes IMU A; that is expected.
4. A third robot Pi terminal for the temperature: `watch -n 5 cat /sys/class/thermal/thermal_zone0/temp`
   (m°C). Before each run it should be below ~70 °C; above 80 °C the Pi slows down and the run is not valid.

## Procedure per run

1. Robot on the floor marks, 12 V on, launch stopped.
2. `./home_only.sh` (homes the gimbal; motors move), then aim the robot so the tag is near the image centre
   (http://<gimbal Pi>:8080).
3. `./stopcam.sh`, `python3 tag_logger.py --check`, `./exp_prep.sh` → READY. If it stops with an ERROR, it says
   what is missing (base_command, predictor, clock sync, model, prediction rate).
4. `./exp_run.sh A 1` (or B, run number; series 2 starts again at A1). Do not touch the robot. Any key
   stops it. Note the robot Pi temperature after the run in `meta.yaml` (`notes`).
5. `./stoplaunch.sh` to let the Pi cool down.

Results: `bags/stab_ab_202612/<run>/` (series 1), `bags/stab_ab2/<run>/` (series 2) (bag in Git LFS, `cam/frames.csv`, `tags.csv`, `control.log`, `meta.yaml`).
The raw videos (~400 MB per run) are not in the repository.

## Known issues

- With K = 0, B integrates small prediction biases in roll and pitch: in B1 the roll setpoint drifted to
  +14.7° and pitch to −7.5° over the run (A1: +2.9°, −0.3°). Visual feedback (or K > 0) would correct this.
- The Kobuki turns asymmetrically (~−5° heading per turn block), so the yaw setpoint ends 20–30° off zero.
- At 6.8 V supply the roll motor oscillates; check `readvolt.py` (normal 11.1–11.9 V) before a session.
