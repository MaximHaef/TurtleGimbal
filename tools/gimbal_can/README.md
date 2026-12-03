# gimbal_can: JC2804 gimbal motors over CAN (bring-up tools)

Stand-alone Python scripts used on 2026-12-03 to bring up the three JC2804 gimbal motors from the
gimbal Pi, home them, stream the camera, and follow an AprilTag. They are **bring-up and test
tools, not the ROS `gimbal_control` node**: they talk to the motors directly and use position
mode. What was learned here (protocol, IDs, axis order) feeds WP3 (CAN driver) and WP4
(kinematics).

## Hardware

| Item | Setting |
|---|---|
| CAN adapter | CANable 2.0, slcan firmware, `/dev/ttyACM0`, 1 Mbit/s, python-can `interface='slcan'` (no sudo) |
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
- The roll axis is unbalanced: limp, it falls to about -90°.
- There is no software emergency stop: **cut the 12 V**. "Stop" in the scripts stops sending;
  the motors keep holding the last target.
- The camera USB dropped once while a motor moved (cable strain or noise). Give the cable slack;
  `gimbal_web.py` reopens the camera automatically.
- At ~27 fps with full-size tag detection the Pi 4 used ~270 % CPU, overheated, throttled and
  froze. `gimbal_web.py` now limits processing to 15 fps and searches for the tag on a half-size
  image. **This low-CPU version is not tested on the Pi yet.** Use a heatsink and fan.

## Files

| File | Moves motors? | What it does |
|---|---|---|
| `jc_probe.py` | no | Listens on the bus, then asks IDs 1-8 for bus voltage. First check of wiring (the first failure was CAN H/L swapped). |
| `jc_read.py` | no | Reads position, velocity and current of IDs 1-3 (relative 0°). |
| `jc_first_move.py [id]` | yes | One motor: closed loop, +5°, -5°. Stops if it moves > 20°. |
| `jc_direction.py` | yes | Each motor in turn +30°, hold, back. Used to find the axis order and directions. |
| `gimbal_home.py` | yes | Homing: enables each motor where it is (target preloaded, so no jump) and ramps it to 0° at `--speed` °/s, roll → pitch → yaw. `--dry-run` only reads. |
| `cam_stream.py` | no | MJPEG camera stream in the browser (port 8080). |
| `tag_track.py` | yes | AprilTag calibration and tracking (library, used by the web page). |
| `gimbal_web.py` | yes (buttons) | Web page on port 8080: camera stream with AprilTag overlay, motor positions, Pi temperature, buttons for home / calibrate / track / stop. |
| `sim_track.py` | no | Offline test of `tag_track` with a simulated gimbal and camera (lag, slow pitch, 0.1 s image latency). |

## Use (on the gimbal Pi)

Dependencies: `python3-can` (python-can), OpenCV with `cv2.aruco` (4.5.4 from Ubuntu works),
numpy. Do not run two of the scripts at once: they share the CAN adapter and the camera.

```bash
python3 jc_read.py                       # where are the motors?
python3 gimbal_home.py --dry-run         # plan only
python3 gimbal_home.py --speed 30        # home all three
```

Web page:

```bash
setsid nohup python3 gimbal_web.py > /tmp/gimbal_web.log 2>&1 < /dev/null &
# open http://user-desktop.local:8080
pkill -f gimbal_web.py                   # stop
```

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
3. **Track**: each new frame with the tag moves yaw/pitch by `clip(-gain · J⁻¹ · [dx, dy], ±3°)`.
   Deadband 12 px; only frames taken ≥ 0.12 s after the last move are used (acting on older
   frames overshot); limits yaw ±90°, pitch ±45°; roll is only held; tag lost → hold. Default
   gain 0.4.

The first hardware run oscillated because pitch had not reached the commanded +5° during
calibration (J underestimated 8 vs ~22 px/deg) and frames lagged. Fixed (encoder-based J,
low-latency frame grabbing, settle time) and checked in `sim_track.py`; **re-calibration and a
new hardware test are still to do.**

```bash
python3 sim_track.py                     # offline, no CAN traffic or motion; prints SIM OK
```

## Safety rules used

- Never move a motor without the person at the gimbal agreeing; one motor at a time.
- Keep hands and cables out of the range before pressing a button.
- Emergency stop = cut the 12 V supply.
