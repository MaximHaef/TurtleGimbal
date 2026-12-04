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
