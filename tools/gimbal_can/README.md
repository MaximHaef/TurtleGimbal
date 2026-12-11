# gimbal_can: JC2804 gimbal motors over CAN (bring-up tools)

Stand-alone Python scripts used on 2026-12-03 to bring up the three JC2804 gimbal motors from the
gimbal Pi, home them, stream the camera, and follow an AprilTag. They are **bring-up and test
tools, not the ROS `gimbal_control` node**: they talk to the motors directly and use position
mode. What was learned here (protocol, IDs, axis order) feeds WP3 (CAN driver) and WP4
(kinematics).

## Hardware

| Item | Setting |
|---|---|
| CAN adapter | CANable 2.0 (STM32G431), candleLight firmware (gs_usb), socketcan `can0` at 1 Mbit/s, python-can `interface='socketcan'` (no sudo). Until 2026-12-04: slcan firmware on `/dev/ttyACM0`. See [CAN adapter](#can-adapter-candlelight-socketcan) |
| Motors | JC2804 (JC28 three-axis kit), 11-12 V |
| Node IDs | 1 = yaw (outer), 2 = roll (middle), 3 = pitch (inner, carries the camera). Set with the vendor tool MotorTool (serial) |
| Camera | USB "DECXIN CAMERA", MJPG 1280x720 at 30 fps; found by name in `/dev/v4l/by-id` because it can re-enumerate as `/dev/video1` |

**Axis order is yaw → roll → pitch** (ID 2 tilts the image, ID 3 nods). This differs from
`CLAUDE.md` / `ARCHITECTURE.md` / the paper (yaw → pitch → roll): eqs. (1) and (2) and the
singularity (here at roll = ±90°) must be checked.

Directions: yaw + = counter-clockwise seen from above; roll + = image rotates counter-clockwise
(camera right side down). Pitch sign not yet fixed.

## CAN protocol (verified on this hardware)

From the vendor STM32 example, checked frame by frame on the motors.

| Command | Request `0x600 + id`, 8 bytes |
|---|---|
| Closed loop (enable) | `2B 00 A2 00 00 01 00 00` |
| Absolute position | `23 00 23 00` + int32 big-endian, 0.01° |
| Relative position | `23 00 25 00` + int32 big-endian, 0.01° (relative 0 = read without moving) |
| Read bus voltage | `4B 00 04 00 00 00 00 00` |

Every command is answered on `0x580 + id` with `2A` + position (int24, 0.01°) + velocity
(int16, 0.01 rpm) + current (int16, 0.01 A).

Not known yet: a CAN command to disable the motor, and speed mode. Ask the vendor for
"JC系列CAN通信协议" before writing a driver that needs them. A vendor "PV" frame (`0x24` +
int32 position + uint16 velocity) exists in the example but was not tested.

## Behaviour to know

- **Motors always power up disabled (limp).** The zero point is stored in the motor (MotorTool
  "设置零点", which also disables the motor; then "使能电机"), but the motor does not go there by
  itself. Homing is the controller's job: `gimbal_home.py` or the web page.
- **After a power cycle a motor can report its position one turn off.** On 2026-12-04 yaw was
  at about -10° but reported 350° (and 367° for +7°). Homing therefore goes to the multiple of
  360° nearest to the reported position (`turn_offset`), the short way, never more than half a
  turn; the old version would have turned yaw -367°. Tracking limits and the web page use the
  angle from that zero (`joint_angle`). Verified on the hardware: yaw homed 367.17° → 360.00°.
- The roll axis is unbalanced: limp, it falls to about -90°.
- There is no software emergency stop: **cut the 12 V**. "Stop" in the scripts stops sending;
  the motors keep holding the last target.
- The camera USB dropped once while a motor moved (cable strain or noise). Give the cable slack;
  `gimbal_web.py` reopens the camera automatically.
- At ~27 fps with full-size tag detection the Pi 4 used ~270 % CPU, overheated, throttled and
  froze. `gimbal_web.py` now limits processing to 15 fps and searches for the tag on a half-size
  image. **This low-CPU version is not tested on the Pi yet.** Use a heatsink and fan.

## CAN adapter (candleLight, socketcan)

Flashed on 2026-12-04 from the slcan firmware (b158aa7) to the canable.io candleLight build for
the CANable 2.0 (`canable2_fw-ba6b1dd.bin`, sha256 `81e6a675…934bf8`). Mainline candleLight
does not support the STM32G431 yet; this build comes from the `multitarget` branch of
normaldotcom/candleLight_fw. The Pi kernel's `gs_usb` driver handles it; the adapter appears as
`1d50:606f canable2 gs_usb`.

**can0 comes up by itself** when the adapter is plugged in. The udev rule
`/etc/udev/rules.d/80-canable-can0.rules` (installed by `flash_candlelight.sh`) runs:

```
ip link set can0 up type can tq 58 prop-seg 7 phase-seg1 7 phase-seg2 2 sjw 1
```

That is the old slcan bit timing exactly: 170 MHz CAN clock, prescaler 10, 1+14+2 tq, SJW 1,
sample point 88.2 %. Don't replace it with `bitrate 1000000`: the kernel would then pick 170 tq
per bit with SJW 1, which tolerates much less clock difference between the nodes.

Checks:
- `ip -details -statistics link show can0`: `bitrate 1000000 sample-point 0.882`, state
  `ERROR-ACTIVE`, error counters 0.
- `python3 can_bench.py socketcan can0 300` (read-only: bus voltage of IDs 1-3, 300 times each).
  Measured on 2026-12-04: 300/300 replies per motor, round trip median 0.77 ms, max 2.4 ms.
  Before, with slcan: median 1.7–2.0 ms, max 3–4 ms.
- `candump can0` shows all traffic (from `can-utils`).
- After the switch, `jc_probe.py`, `jc_read.py` and homing (`gimbal_home.py --speed 30`) were
  run on the hardware and work as before (2026-12-04).

Differences from slcan:
- If nothing acknowledges the frames (12 V off, wiring), they stay queued and `send` fails after
  about 10 frames. `gimbal_home.send` turns that into "no reply". Queued frames go out once the
  bus works again. To clear the queue and the error state, unplug and plug in the adapter (udev
  sets can0 up again). Expected from the socketcan queue sizes; not yet tried with the 12 V off.
- Several programs can open `can0` at the same time (each sees all frames). It is still not
  allowed to run two of the scripts at once: they would mix up each other's replies.

Flashing again (e.g. a new adapter). Done by you, on the gimbal Pi:
1. `sudo apt install -y dfu-util can-utils`; put `canable2_fw-ba6b1dd.bin` from
   `https://canable.io/builds/canable2/candlelight/` next to `flash_candlelight.sh`.
2. Unplug the adapter. Bridge the two pads marked BOOT (tweezers) while plugging it in, then let
   go. `lsusb` must show `0483:df11 STM Device in DFU Mode`.
3. `sudo bash flash_candlelight.sh`: checks the file, backs up the flash, flashes, reads it back
   and compares, installs the udev rule. It must end with `VERIFY OK` and `DONE`.
4. Unplug and plug in the adapter normally.

Back to slcan: in DFU mode, `sudo dfu-util -d 0483:df11 -c 1 -i 0 -a 0 -s 0x08000000:leave -D
canable2-b158aa7.bin` (from `https://canable.io/builds/canable2/slcan/`), then change the scripts
back to `can.Bus(interface='slcan', channel='/dev/ttyACM0', bitrate=1000000)`. The flash backup
taken on 2026-12-04 is identical to that file.

## Files

| File | Moves motors? | What it does |
|---|---|---|
| `flash_candlelight.sh` | no | Flashes candleLight onto the CANable 2.0 and installs the can0 udev rule (see above). Run with sudo, adapter in DFU mode. |
| `can_bench.py` | no | Reads bus voltage of IDs 1-3 N times; replies and round-trip times. `can_bench.py socketcan can0 300` |
| `jc_probe.py` | no | Listens on the bus, then asks IDs 1-8 for bus voltage. First check of wiring (the first failure was CAN H/L swapped). |
| `jc_read.py` | no | Reads position, velocity and current of IDs 1-3 (relative 0°). |
| `jc_first_move.py [id]` | yes | One motor: closed loop, +5°, -5°. Stops if it moves > 20°. |
| `jc_direction.py` | yes | Each motor in turn +30°, hold, back. Used to find the axis order and directions. |
| `gimbal_home.py` | yes | Homing from the command line: enables each motor where it is (target preloaded, so no jump) and ramps it to 0° at `--speed` °/s, roll → pitch → yaw. `--dry-run` only reads. The CAN driver itself is `src/gimbal_control/gimbal_control/jc2804.py` (shared with the ROS package). |
| `pkg_path.py` | no | Makes `gimbal_control` importable from the tools without building it: a copy next to the scripts (on the Pi: `~/gimbal_can/gimbal_control/`) or `../../src/gimbal_control`. |
| `cam_stream.py` | no | MJPEG camera stream in the browser (port 8080). |
| `tag_track.py` | yes | AprilTag calibration and smooth tracking (library, used by the web page). |
| `gimbal_web.py` | yes (buttons) | Web page on port 8080: camera stream with AprilTag overlay (fixed on the left; only the control panel on the right scrolls), motor positions, Pi temperature, buttons for home / calibrate / track / IMU stabilisation (+ image feedback, reference run) / stop. |
| `sim_track.py` | no | Offline test of `tag_track` with a simulated gimbal and camera (lag, slow pitch, 0.1 s image latency); also checks that tracking moves smoothly. |
| `imu_a.py`, `imu_stab.py` | yes (`imu_stab`) | IMU A reader and the IMU stabilisation loop with optional image feedback (see below). |
| `tag_check.py` | no | Offline: independent check of the stabilisation with an AprilTag (reference run + stabilisation run, see below). |
| `sim_vision.py` | no | Offline test of IMU stabilisation + image feedback (gyro drift, camera translation, 15 fps, 0.1 s latency). |
| `actuation_delay.py` | no | T_a per joint (setpoint → measured angle) from `stab_*.csv` logs or `gimbal_control` bags, for `actuation_delay` in `gimbal.yaml`. `python3 actuation_delay.py stab_*.csv` |
| `kin_view.py` | no | Read-only web page on port 8081: encoder angles + IMU A through the gimbal kinematics (`src/gimbal_control/gimbal_control/kinematics.py`). See below. |

## Use (on the gimbal Pi)

Dependencies: `python3-can` (python-can), OpenCV with `cv2.aruco` (4.5.4 from Ubuntu works),
numpy. Do not run two of the scripts at once: they share the CAN adapter and the camera.

```bash
python3 jc_read.py                       # where are the motors?
python3 gimbal_home.py --dry-run         # plan only
python3 gimbal_home.py --speed 30        # home all three
```

Web page (camera stream, homing, AprilTag tracking). From the laptop:

```bash
ssh user@user-desktop.local
cd ~/gimbal_can
setsid nohup python3 gimbal_web.py > /tmp/gimbal_web.log 2>&1 < /dev/null &
```

Then open **http://user-desktop.local:8080** in a browser on the same network (or
`http://<gimbal Pi IP>:8080`; the Wi-Fi IP is DHCP and changes). `setsid nohup` keeps the page
running after you close the SSH window. Messages and errors go to `/tmp/gimbal_web.log`
(`cat /tmp/gimbal_web.log`). Stop it with:

```bash
pkill -f gimbal_web.py
```

`~/gimbal_can` on the gimbal Pi is a copy of this folder; after changing the files here, copy them
there again.

Options: `--port`, `--rotate 0|90|180|270`, `--device /dev/videoN`, `--fps` (default 15),
`--detect-scale` (default 0.5; 1.0 finds smaller or farther tags at more CPU).

The page has **no password**: anyone on the network can move the gimbal. Stop it when not in use.

## AprilTag tracking

Tag: family tag36h11, ID 0, about 10 cm, printed at 100 %. Detection uses OpenCV
`cv2.aruco.DICT_APRILTAG_36h11` (no extra package). On the page dx + = right and dy + = up
(the image itself is shown unrotated).

1. **Home** (after every power-up).
2. **Calibrate**: hold the tag still near the cross. Yaw, then pitch, moves +5° and back; the tag
   shift per degree measured with the encoder gives J (2x2 px/deg, rows dx dy, columns yaw pitch),
   saved to `~/gimbal_can/track_calib.json`. Aborts if a motor moved < 2°, the tag was lost, or
   det(J) is too small. Expected J is about ±20 px/deg on the diagonal at 960x540.
3. **Track**: a loop every 20 ms. Each new frame with the tag gives a goal: the yaw/pitch where
   the tag would be centred, `q(frame time) − J⁻¹ · [dx, dy]`, with q(frame time) the encoder
   angles when the frame was taken (frame grab time − 0.05 s), so camera lag does not make it
   overshoot. The targets move towards the goal at `gain·10 · (goal − target)` per second
   (gain 0.4 → time constant 0.25 s), at most 60 °/s and 400 °/s², and are sent every 20 ms.
   Deadband 12 px; limits yaw ±90°, pitch ±45°; roll is only held; tag lost → slow down and hold.

History: the first hardware run oscillated (pitch had not reached +5° during calibration, frames
lagged); then the tracker jumped the target once per frame and waited 0.12 s for the motor, which
moved in jerks at about 5 Hz. The smooth version above was confirmed on the hardware on
2026-12-05. A re-calibration that day gave yaw +21.8 px/°, pitch −11.4 px/° (the earlier 4.8 px/°
for pitch was suspicious).

```bash
python3 sim_track.py                     # offline, no CAN traffic or motion; prints SIM OK
```

## Kinematics check on the real gimbal (`kin_view.py`, read-only)

Checks `kinematics.py` (Task 4) on the hardware without moving a motor. The only CAN frame it
sends is "relative 0°" (`23 00 25 00 00 00 00 00`, a status read, as `jc_read.py`), checked
before every send. IMU A is read directly over I2C with the same reader as `imu_node`.

Needs `src/gimbal_control/gimbal_control/` next to it or at `../../src/gimbal_control` (it is found
in the repo layout automatically), plus the BNO08x packages used by `imu_node`.

```bash
python3 kin_view.py                                  # open http://user-desktop.local:8081
python3 kin_view.py --calibration /path/imu_a_calibration.yaml --log kin_run1.csv
python3 kin_view.py --no-imu                         # encoders only
```

Do not run it together with `gimbal_web.py` / `gimbal_home.py` (same CAN adapter) or `imu_node`
(same IMU A). Options: `--axis-order yaw_roll_pitch|yaw_pitch_roll`, `--signs YAW PITCH ROLL`
(+1/-1 motor → joint; the pitch sign is not verified yet), `--rate` (Hz, default 50), `--lam`
(damping of the displayed q̇_ff only, not a chosen controller value), `--tau` (s, derivative
filter), `--imu-bus`, `--imu-address`.

The page shows, in ° and °/s:

| Row | Meaning |
|---|---|
| q | joint angles [yaw, pitch, roll] from motor IDs 1, 3, 2 |
| q̇ | joint rates, filtered derivative of the encoder angles |
| q̇_ff | −J#_λ ω_G: the joint rates that would cancel the base rotation (eq. 10) |
| ω_G | IMU A gyro, calibrated, rotated into the robot frame B with ᴮR_A (ARCHITECTURE.md §5.3), then into the gimbal base frame G (see below) |
| ᶜω_C | ᴳR_Cᵀ (ω_G + J q̇): camera rate from IMU A + encoders ("virtual IMU B") |
| \|cos roll\| | distance from the singularity (red below 0.3) |

The plot shows |ω_G| (grey) and |ᶜω_C| (green) over the last seconds.

**Gimbal mounting.** The kinematics work in the gimbal base frame G: x = where the camera looks at
yaw 0, z up. On this robot the gimbal is turned about z: at yaw 0 the camera looks to the Kobuki's
**right** (G x = −B y), so ω_G = ᴳR_B ω_B with ᴳR_B = R_z(−90°)ᵀ (`GIMBAL_YAW_IN_B_DEG = -90` in
`imu_a.py`; change it if the gimbal is mounted differently). Found on 2026-12-04: before this
correction, pitch reacted to the Kobuki's left/right tilts instead of forward/back tilts.

**Checklist** (motors limp: cut and restore 12 V; hold the roll joint, it falls to about −90°):

1. Base still, turn ONE joint by hand: only that joint's q̇ moves. Note each sign (yaw + =
   counter-clockwise from above, roll + = camera right side down, pitch + = record what you see).
2. Base still, nothing touched: ω_G and ᶜω_C stay near 0 (only gyro noise).
3. Hold the **camera** still (pointed at something far away) and rotate the **base** with the
   other hand: the joints turn and ω_G is large, but ᶜω_C must stay near 0 and q̇ ≈ q̇_ff.
   If ᶜω_C is large, the axis order, a joint sign or ᴮR_A is wrong; test one axis at a time and
   fix it with `--signs` / `--axis-order`.

Results on 2026-12-04:
- Check 1: motor → joint signs **yaw +1, pitch −1, roll +1** (pitch: nose down = motor angle
  decreases). These are the defaults in `imu_a.py` (`JOINT_SIGNS`) and `kin_view.py --signs`.
- With roll left at about −75° (limp), turning the camera horizontally moved yaw and pitch
  together in opposite motor directions (ratio −0.69): the pitch axis is then nearly vertical,
  as the model predicts near the roll singularity.
- Check 3 was inconclusive: holding the camera with one hand did not keep it still (the yaw joint
  turned 18° for 78° of base rotation; limp motors have drag). A check against the camera image
  (AprilTag) is planned instead.

`imu_a.py` holds what kin_view and imu_stab share: the `gimbal_control` import path, IMU A
(`ImuA`), ᴮR_A, motor IDs and joint signs.

## Stabilisation from IMU A (step B, `imu_stab.py`)

The ROS node `gimbal_control` (`src/gimbal_control/README.md`) now does the same in its `feedback_only` mode and adds the prediction in `prediction_assisted`; it reads IMU A from `imu_node` instead of the sensor.

First use of the kinematics on the motors: feedforward only (eq. 10, no camera feedback). Every
20 ms: ω_G from IMU A (base rate in the gimbal frame G) → rates of the enabled joints q̇_e = −J_e#_λ ω_G (`kinematics.py`, J_e = the
columns of J^B_ω for the enabled joints; all three enabled = q̇_ff of eq. 10) → each target moves by
q̇ · dt (position mode, the only mode verified on this hardware). Disabled joints are held; they must
start within 10° of zero (home first). Limits: yaw ±45°, pitch ±30°, roll ±20° by default (max 90 /
45 / 30; roll stays far from the ±90° singularity), rate ≤ 60 °/s. No IMU A sample for 0.2 s →
hold. Stop → hold. It drifts slowly (it integrates the gyro); camera feedback will remove that.
Every run writes `stab_MMDD_HHMMSS.csv` next to the script (wx, wy, wz = ω_G in °/s, commanded rates, targets and
measured joint angles).

On the web page: section "IMU 穩定": tick the joints, set the ranges and the rate, "開始 IMU 穩定",
then "停止". IMU A is opened at the first use, so do not run `imu_node` or `kin_view.py` at the same
time. Stand-alone: `python3 imu_stab.py --axes yaw pitch roll` (Ctrl-C to stop).

Hardware checklist: home first; hands and cables clear (the camera USB cable needs slack for ±45°
yaw); 12 V switch within reach; add one joint at a time; turn or tilt the base slowly first.

Yaw only, 2026-12-04 (camera angle from IMU A + encoders, not an independent measurement):

| Run | Rate limit | Base peak | Joint / base | Camera vs base (rms) | Lag |
|---|---|---|---|---|---|
| slow turns | 30 °/s | 56 °/s | −0.965 | −88 % | 60 ms |
| fast turns | 30 °/s | 85 °/s | −0.742 | −45 % (rate limit hit 17 % of the time) | 60 ms |
| faster | 30 °/s | 122 °/s | −0.621 | −46 % (33 %) | 60 ms |
| fast turns | 60 °/s | 91 °/s | −0.906 | −86 % | 60 ms |

The remaining error at high speed comes mostly from the ~60 ms lag (at 80 °/s that is ~5°): this is
what the prediction (feedforward at t + T_a) is for. Motor following error stayed below 5°.

(The yaw runs are unaffected by the mounting correction: a rotation about z keeps the z axis.)

Pitch, roll and all three, 2026-12-04, after the mounting correction (slow tilts by hand, base up to
~23 °/s; camera orientation from IMU A + encoders, not an independent measurement):

| Run | Base motion | Joint / base | Camera vs base (rms) | Lag | Max follow error |
|---|---|---|---|---|---|
| pitch only | 37° p-p about G y | −1.004 | 0.31° vs 7.6° (−96 %) | 40 ms | 2.5° |
| roll only | 26° p-p about G x | −1.005 | 0.26° vs 5.1° (−95 %) | 40 ms | 1.1° |
| yaw + pitch + roll | turns and tilts, mixed, up to 14° | — | 0.38° vs 6.4° (−94 %) | 40 ms | 1.6° |

For the three-axis run, "camera vs base" is the 3-D rotation angle from the start pose (base
orientation integrated from ω_G, camera = base · ᴳR_C(q)). No limit or rate cap was hit; the camera
ended 0.07° from its start orientation.

### Independent check with an AprilTag (`tag_check.py`)

The numbers above compute the camera orientation from IMU A + encoders, so an error in the model
would not show. Here the camera measures: a tag fixed in the room moves in the image when the
camera rotates. No camera intrinsics are needed:

1. **Reference run** (tick "對照組" on the web page): all joints held, so camera = base. Turn, tilt
   forward/back and tilt sideways. A 3x3 map from camera rotation (IMU A) to tag image features
   [cx, cy, angle] is fitted.
2. **Stabilisation run**: the camera rotation measured from the tag is compared with the base
   rotation and the IMU A + encoder estimate.

Every run writes `stab_` / `ref_MMDD_HHMMSS.csv` and `tags_MMDD_HHMMSS.csv` (tag corners per frame,
same monotonic clock `tm`). `python3 tag_check.py ref.csv tags_ref.csv stab.csv tags_stab.csv`.

Result 2026-12-05, tag at about 1.1 m (fit R² 0.95–0.996):

| | Base | Camera from the tag | Camera from IMU A + encoders |
|---|---|---|---|
| 3-D rotation rms | 16.9° | 3.1° (−82 %) | 0.54° (−97 %) |
| yaw | 15.9° | 1.7° (−89 %) | 0.4° |
| pitch | 5.4° | 2.2° (−60 %) | 0.3° |

Most of the gap correlates with the base yaw angle: the camera sits about 10 cm from the Kobuki's
turning centre, so turning the base translates the camera, and at 1.1 m 1 cm looks like 0.5°. The
IMU feedforward cannot see translation; the image feedback below handles it. (A tag at ≥ 3 m would
separate rotation from translation, but the application works at about 1 m.)

### IMU + image feedback

The ROS nodes now run the same: `vision` (camera + tag, `src/gimbal_vision`) and the image feedback in `gimbal_control` (`vision_feedback.py`, identical rates). This tool stays as the reference and for calibration (button ①).

Tick "加上 tag 影像反饋" in the "IMU 穩定" section (needs the tracking calibration). On top of the
IMU feedforward, yaw and pitch get `gain·10 · (d − correction applied since the frame)` deg/s,
with `d = −J_joint⁻¹ · [dx, dy]` the correction that would centre the tag (J from the tracking
calibration, times the joint signs). Subtracting what was already applied since the frame was
taken (looked up at frame time − 0.05 s) keeps the 0.1 s camera lag from causing overshoot.
Deadband 12 px, at most 30 °/s. "影像增益" 0.2 → time constant 0.5 s; higher is faster but can
oscillate because of the camera lag. The CSV then also has fb_yaw, fb_pitch, tag_dx, tag_dy.

It fixes what the IMU cannot see (gyro drift, camera translation, slow errors) and keeps the tag
centred; it cannot remove fast shake (15 fps, 0.1 s latency): that is the prediction's job.
`sim_vision.py` (offline): mean tag offset 161 px → 10 px (gain 0.2), shake unchanged.

Hardware, 2026-12-05, tag at about 1.1 m, three axes, base turned and tilted by hand:

| | IMU only | IMU + image (gain 0.2) |
|---|---|---|
| Base motion | rms 8.9°, max 18.8° | rms 11.6°, max 30.7° |
| Tag mean position | 83 px left of centre | centred (dx −5, dy +3 px) |
| Tag shake (std) dx / dy | 74 / 33 px | 39 / 21 px |
| Over time | 67 → 140 → 230 px (drifts away) | back to 8 px in the last 6 s |

The two runs had different hand motions, so this is a rough comparison. The largest offset with
image feedback (65 px) was while yaw sat at its ±45° limit.

## Safety rules used

- Never move a motor without the person at the gimbal agreeing; one motor at a time.
- Keep hands and cables out of the range before pressing a button.
- Emergency stop = cut the 12 V supply.
