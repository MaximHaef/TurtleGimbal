# gimbal_control

## IMU A wiring and Pi setup

IMU A is a board labelled **HW-921 / GY-BNO055**. The chip on it is a **BNO08x**, not a BNO055: it answers at **0x4B** and speaks the BNO08x packet protocol (SHTP). PS0/PS1 are not broken out, so the board only works over I2C.

It runs on a **software I2C bus** (`/dev/i2c-3`), not the Pi's hardware I2C. The BNO08x holds the clock line low while it is busy (clock stretching), and the Pi's hardware I2C handles that badly: random read errors and corrupt values.

### Wiring (Pi powered off)

| IMU pin | Pi 4 header pin | |
|---|---|---|
| VIN | 1 | 3.3 V. Not 5 V: some boards pull SDA/SCL up to VIN |
| GND | 9 | Any GND pin works |
| SDA | 16 | GPIO23 |
| SCL | 18 | GPIO24 |
| ADR / ADD | open | The board pulls it high → 0x4B. Low → 0x4A |
| INT | open | Data-ready output. Optional, for reading on data-ready instead of polling |
| BOOT | open | **Never to GND**: low at reset starts the firmware-update mode |
| RST | open | Touching it (or BOOT) resets the sensor. Insulate the open pins, or better tie RST to 3.3 V via ~10 kΩ |

IMU B was dropped (Paper_changes.md §10). Should a second BNO08x ever be added, it can't share the bus at the same address. Either pull its ADR low (0x4A), or better, give it its own software bus (e.g. `bus=4` on GPIO5/6, pins 29/31), so one stalled sensor can't block the other.

### Pi setup (once)

1. Add the software I2C bus to `/boot/firmware/config.txt` and reboot:
   ```
   dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=23,i2c_gpio_scl=24,i2c_gpio_delay_us=2
   ```
2. Give the user access to I2C without sudo: `sudo usermod -aG dialout $USER`, then log in again.
3. Install the tools and Python libraries:
   ```bash
   sudo apt install -y i2c-tools python3-pip
   python3 -m pip install --user adafruit-circuitpython-bno08x adafruit-extended-bus
   ```
4. Check: `i2cdetect -y 3` shows `4b`.

### Troubleshooting

| `i2cdetect -y 3` shows | Likely cause |
|---|---|
| Nothing | No power (VIN/GND), SDA/SCL swapped, a bad solder joint, or the chip doesn't start (e.g. the 32.768 kHz crystal next to the chip is missing) |
| Every address 0x08–0x77 | SDA held low: an unpowered board connected to SDA, or SDA shorted to GND |
| `4b` | OK |

`imu_node` and `imu_calibrate` use bus 3 and 0x4B by default (`gimbal.yaml`). Tested: gyro reports at 100 and 200 Hz arrive at the requested rate; at 250 Hz and above the stream stalls without errors.

**Sensor resets.** The BNO08x resets itself when RST/BOOT is touched, a wire is loose, or the supply glitches. Seen on the bench (2026-11-26): a corrupt read, ~3 s without data, ~3 s of `[Errno 6] No such device or address`, then a "reset complete" packet. After a reset it has no reports enabled and its own dynamic calibration is on again. `open_bno08x` (`Bno08xPoller`) catches the reset-complete packet and enables the reports and the `dynamic_calibration` setting again, retrying while the sensor boots; it does the same after 1 s without a sample (a stall), and if that brings no sample within another second (the sensor hangs, e.g. reads only 0xFF) it sends a soft reset first, as at startup. All-0xFF reads are counted, not printed. `imu_node` logs a warning with the count in its 5 s report; `imu_calibrate` discards a pose recorded across a reset or stall. The data around a reset is missing (a few seconds), so a reset during a recording shows up as a gap in the bag.

## IMU A static calibration

`imu_calibrate` fits, in the sensor frame:

```
accel = K (accel_raw - b_a)     K upper triangular: 3 scales + 3 axis non-orthogonalities
gyro  = gyro_raw - b_g
```

K and b_a are fitted so that the calibrated acceleration has length g in every still pose (Levenberg–Marquardt, 9 parameters, at least 9 poses). b_g is the mean gyro reading over all still poses. A full 3×3 K can't be found this way, because a rotation of K leaves ‖K d‖ unchanged. The mounting rotation from sensor to base frame B is a separate step. The gyro scale can't be found at rest.

The fit is applied on top of the BNO08x reports that `open_bno08x` enables (the sensor's calibrated accelerometer and gyroscope, with factory scale). The BNO08x's own dynamic calibration would keep changing its internal bias correction while it runs, so `open_bno08x` turns it off by default (`imu_calibrate` and `imu_node` parameter `dynamic_calibration: false`). Calibration and operation must use the same setting.

### Checklist (gimbal Pi, done by you)

1. Stop everything else that reads IMU A (`imu_node`, `gimbal_control`). Only one process may talk to the sensor.
2. Let the IMU warm up for about 5 min after power-on. Gyro bias depends on temperature.
3. `source install/setup.bash`, then `ros2 run gimbal_control imu_calibrate`. It must not print `sensor did not acknowledge turning off dynamic calibration`; if it does, stop and report it. Options: `--bus 3 --address 0x4B --report-interval 0.01` (the defaults match `gimbal.yaml`), `--gravity <local g>`, `--duration 3`, `--out DIR`.
4. For each pose: put the IMU (or the whole gimbal base) down still, in a new orientation, and press Enter. The script waits 1 s, records 3 s, and rejects the pose if it moved, is within 15° of an earlier pose, or the sensor reset meanwhile.
   - Hold it by the board edges or the mount, not by the pins: a finger on RST/BOOT resets the sensor.
   - First the 6 poses with each axis up and down, then 8–12 tilted ones (cube edges and corners).
   - Resting it on a surface or against a block is better than holding it by hand.
   - Watch `coverage`. It should end well above 0.1; 1/3 is a perfectly even spread.
5. Type `f` to fit (`u` undoes the last pose, `q` quits). Check the report:
   - `| |a| - g | rms` should drop clearly, e.g. from ~0.1 to ~0.01 m/s². A large calibrated rms means a pose wasn't truly still, or the sensor isn't linear.
   - The diagonal of K should be close to 1, and off-diagonals ≪ 0.1.
   - Gyro `spread over poses` shows how stable b_g is. It should be small compared with b_g.
6. Output: `DIR/raw.npz` (all windows) and `DIR/imu_a_calibration.yaml`. To fit again later without the sensor (e.g. with another g): `ros2 run gimbal_control imu_calibrate --refit DIR/raw.npz`.
7. To use it, copy the YAML to `src/gimbal_bringup/config/imu_a_calibration.yaml` and set `calibration_file` of `imu_a` in `gimbal.yaml` to its absolute path. `imu_node` then logs `calibration <path>` at startup and publishes the calibrated values on `/gimbal/imu_a`; `/gimbal/imu_a/raw` always carries the uncalibrated sensor reports. For data collection, also copy the YAML into each bag (`tools/excitation/README.md` §2.2).

Gyro bias changes with every power-up and with temperature, so the stored b_g is only a starting value. Re-estimating it while the robot stands still at startup is the usual next step.

## Gimbal kinematics (`kinematics.py`)

Pure Python, no hardware: eqs. (1), (2) and the joint-rate commands of eq. (10) from `Bravo_Team.md`.

- `q = [ψ, θ, φ]` = [yaw, pitch, roll] in rad, always in this order; the columns of J^B_ω follow it.
- `GimbalKinematics(axis_order, R_0)`: `axis_order='yaw_roll_pitch'` (default, the order measured on the real gimbal on 2026-12-03: ᴮR_C = Rz(ψ) Rx(φ) Ry(θ) R_0, singular at roll = ±90°) or `'yaw_pitch_roll'` (the paper's eq. 1 and 2, singular at pitch = ±90°). Until the paper and ARCHITECTURE.md are updated, the two disagree on purpose.
- `jacobian(q)` = J^B_ω, `R_BC(q)`, `feedforward_rates(q, ω̂_B, lam)` = q̇_ff, `feedback_rates(q, e_R, K_R, lam)` = q̇_fb, `damped_pinv(J, lam, lam_max, sigma_min)` = J#_λ (optional extra damping near the singularity; off by default, as in the paper).
- `camera_rate_estimate(q, q̇_measured, ω_B)`: a "virtual IMU B", the camera rate in the camera frame from IMU A and the encoders. It depends on the model (axis order, R_0, joint offsets) and on the encoder rates, so it is not an independent measurement; evaluate stabilization with an independent check (e.g. AprilTag jitter).
- `Limit(q_min, q_max, q_dot_max, q_ddot_max)`: all values required (none are chosen yet, ARCHITECTURE.md §5.3). Acceleration, then velocity and angle limits; the angle limit wins, the rate is also bounded by √(2·a·distance) so the joint brakes in time; outside the range only motion back is allowed.
- Joint offsets and motor directions are the motor driver's job (motor IDs 1 yaw, 2 roll, 3 pitch; see `tools/gimbal_can/README.md`).

Tests: `python3 -m pytest -p no:cacheprovider src/gimbal_control/test/test_kinematics.py` (includes the hand check: yaw 0°, roll 30°, pitch 0°, base 20 °/s about y → yaw +11.55 °/s, roll 0, pitch −23.09 °/s).

## JC2804 motor driver (`jc2804.py`)

The CAN driver for the gimbal motors, moved unchanged from `tools/gimbal_can/gimbal_home.py`
(verified on the hardware 2026-12-03/04) so that the ROS nodes and the tools share one copy.
CANable 2.0 with candleLight firmware, socketcan `can0` (`open_bus()`); motor IDs 1 yaw, 2 roll,
3 pitch. Only the verified commands: closed loop on, absolute position (0.01°), relative 0 = read.

- `send(bus, node, data)` → reported position in motor degrees, or None (no reply or TX queue full
  after the 12 V was cut: replug the CANable).
- `read`, `enable_hold` (target preloaded with the current position, so enabling does not jump),
  `ramp`, `home` (the short way, see `turn_offset`), `turn_offset` / `joint_angle` (a motor can
  report one turn off after a power cycle), `Abort`.
- Angles are motor degrees; joint angles in the kinematics' sign convention are
  `sign · joint_angle(pos)` with the signs yaw +1, pitch −1, roll +1 (`tools/gimbal_can/imu_a.py`).

Tests (simulated bus): `python3 -m pytest -p no:cacheprovider src/gimbal_control/test/test_jc2804.py`.
Needs `python3-can` on the Pi; the tests use a stand-in when it is missing.

## Control node (`control_node`)

The control loop on the gimbal Pi (Paper_changes.md §9–§11, ARCHITECTURE.md §4.3). It is the ROS version of `tools/gimbal_can/imu_stab.py` with the prediction added. Modules (pure Python, tested without ROS or hardware):

| Module | What |
|---|---|
| `lookahead.py` | The newest `/gimbal/prediction`: eq. (8) weights updated with each IMU A sample (also those that arrived before the prediction), weighted mean (eq. 9) at any time in the horizon |
| `controller.py` | One tick: feedforward, limits, setpoint integration (eq. 11). Modes below |
| `vision_feedback.py` | Image feedback q̇_fb on yaw and pitch from the AprilTag offset (`/gimbal/tag`), ported unchanged from `tools/gimbal_can/imu_stab.VisionFeedback` (checked: identical rates) |
| `motors.py` | The three JC2804 motors in joint radians (IDs, signs, turn offset, follow-error abort) on top of `jc2804.py` |
| `control_node.py` | ROS wrapper: subscriptions, loop thread, CAN, `/gimbal/control_state` |

**Modes** (parameter `mode`, switchable at runtime: `ros2 param set /gimbal_control mode prediction_assisted`):

- `feedback_only`: the joints cancel the live IMU A base rate, q̇ = −J#_λ ω_gyr(t_s). This is what `imu_stab.py` did on the hardware, and the baseline for the comparison.
- `prediction_assisted`: joint i cancels the predicted base rate at t + T_a,i, the weighted mean of eq. (9). The parameter `innovation_gain` K adds K·(ω_gyr(t_s) − ω̂(t_s)). K = 0 is the paper's form and the default: the offline replay found it best for T_a ≥ 40 ms (Paper_changes.md §11). While the newest prediction does not reach t + T_a,i, the joint uses the live rate as in `feedback_only`. The 5 s log line shows how often the prediction was used.

**In every tick:**
- The rates are clipped to `rate_limit` (and `accel_limit`, if > 0) and integrated into the setpoints `q_ref`.
- `q_ref` is kept within `joint_limits` and within `follow_limit` (e_max) of the measured angles, then sent over CAN.
- IMU A older than `imu_timeout`: all joints hold.
- No CAN reply, or a motor more than `follow_abort` from its target: the loop stops and the motors hold their last setpoint. Cut the 12 V to release them.
- **Image feedback** (both modes): each frame on `/gimbal/tag` gives the yaw/pitch correction that would centre the tag, −J⁻¹·(dx, dy) with the tracking calibration J (`tag_calibration_file`). It is applied at `10·vision_gain` per second, minus what was already applied since the frame's exposure, so the camera latency does not cause overshoot. Deadband `vision_deadband` px, at most `vision_max_rate`. No tag → no correction. Roll gets none. `vision_gain: 0` turns it off.

**Inputs:**
- `/gimbal/imu_a` from `imu_node`. `gimbal.launch.py` starts `imu_node` too. Never run it together with `imu_stab.py`, `kin_view.py` or `gimbal_web.py`.
- `/gimbal/prediction` from the predictor.
- `/gimbal/tag` from the `vision` node (started by `gimbal.launch.py`). Never run it together with `gimbal_web.py` (same camera).
- IMU A is rotated into B with the R_BA of the same `model` as the predictor (the launch argument `model:=` sets both), or with `mounting_file`. **Keep both nodes on the same R_BA.**

**Output:** `/gimbal/control_state` (`gimbal_interfaces/GimbalControlState`) every tick, with all internal signals.

**Parameters:** `gimbal_bringup/config/gimbal.yaml`. Two are TBD and must be set:
- `control_period`: `imu_stab` used 0.02 s.
- `actuation_delay`: T_a per joint, only needed for `prediction_assisted`. Measure it with `tools/gimbal_can/actuation_delay.py`.

**Test without motors** (`dry_run: true`: no CAN; the measured angles are the setpoints). Replay a bag that has `/gimbal/imu_a` and `/gimbal/prediction` with sim time, in an isolated domain (`ROS_LOCALHOST_ONLY=1`, `ROS_DOMAIN_ID` ≠ 0):

```bash
ros2 run gimbal_control control_node --ros-args -r __node:=gimbal_control -p use_sim_time:=true \
  -p control_period:=0.02 -p "actuation_delay:=[0.05, 0.04, 0.04]" -p mode:=prediction_assisted \
  -p dry_run:=true -p model:=unet_m
ros2 bag play <bag> --clock 200 --topics /gimbal/imu_a /gimbal/prediction
```

### Hardware checklist (gimbal Pi, done by you)

Safety as for `imu_stab`:
- Home the gimbal first.
- Hands and cables clear; the camera USB cable needs slack for ±45° yaw.
- 12 V switch within reach.
- Add one joint at a time.
- No `gimbal_web.py`, `imu_stab.py` or `kin_view.py` running (same CAN adapter and IMU).

1. **T_a.** On the Pi, run `python3 ~/gimbal_can/actuation_delay.py ~/gimbal_can/stab_*.csv`, using the logs of the earlier `imu_stab` runs. Write the median per joint into `actuation_delay` in `gimbal.yaml` (order yaw, pitch, roll) and into ARCHITECTURE.md §5.3. Set `control_period: 0.02`. Rebuild (`colcon build --packages-select gimbal_bringup`).
2. **Inputs.**
   - chrony synced (`chronyc tracking`).
   - `imu_a.calibration_file` set.
   - The predictor's `model` / `mounting_file` match the current IMU A mounting (ARCHITECTURE.md §5.3: R_BA is to be measured again).
   - `~/gimbal_can/track_calib.json` exists and the camera has not been remounted since. Otherwise calibrate again with `gimbal_web.py` (button ①, with `gimbal_web` alone; stop it afterwards).
3. **Yaw only, robot still, IMU only.**
   - Set `axes: [yaw]`, `mode: feedback_only`, `vision_gain: 0.0`, then `ros2 launch gimbal_bringup gimbal.launch.py`.
   - The log shows `control loop running` with angles near 0.
   - Turn the robot slowly by hand: the camera should keep its heading, as with `imu_stab`.
   - Stop with Ctrl-C: the motors keep holding.
4. **All three joints.** Repeat with `axes: [yaw, pitch, roll]`, tilting the base gently by hand.
5. **Image feedback.**
   - Fix the AprilTag (tag36h11) about 1 m away, near the image centre. Set `vision_gain: 0.2` and launch again.
   - The `vision` log shows about 15 fps with the tag in about 100 % of frames. `ros2 topic echo /gimbal/tag --field dx` changes when you move the tag.
   - The log line `image feedback gain 0.2` appears at start; a warning about `tag_calibration_file` means no feedback.
   - Turn and tilt the base by hand: the tag stays near the centre and drifts back after the motion (as `imu_stab` + image feedback on 12-05). If it oscillates, lower `vision_gain`.
   - To watch the image: `publish_image: true` and `rqt_image_view /gimbal/camera/annotated/compressed` on a machine in the same ROS domain.
6. **Prediction.**
   - Drive the robot slowly with the keyboard node and run `ros2 param set /gimbal_control mode prediction_assisted`.
   - The 5 s log line should show `prediction used` close to 100 % and about 20 predictions/s.
   - Mean `compute` well below the period; no growing `overruns`.
7. **Comparison run.** Play the same excitation sequence twice, once per mode, and record:
   `ros2 bag record -s mcap /gimbal/control_state /gimbal/imu_a /gimbal/prediction /gimbal/tag /base_command /odom /cmd_vel`
   Note which bag used which mode.
8. **Afterwards.**
   - Measure T_a again from the bags: `actuation_delay.py --bag <bag>`.
   - Note the values and anything unexpected, such as jerky motion in the drivers' trapezoid mode (Paper_changes.md §9, "Still to check").

Tests: `python3 -m pytest -p no:cacheprovider src/gimbal_control/test/` (`test_lookahead.py`, `test_controller.py`, `test_vision_feedback.py`, `test_motors.py` cover the node's logic).
