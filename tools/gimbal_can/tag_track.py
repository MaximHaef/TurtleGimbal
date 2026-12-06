"""AprilTag tracking with yaw (ID1) and pitch (ID3); roll (ID2) is only held.

calibrate(): moves yaw, then pitch, +CAL_STEP deg and back, and measures how far the tag moves on
the screen. This gives J (2x2, px per deg): [dx, dy] change = J @ [yaw, pitch] change, with dx + =
right and dy + = up on the screen. Measuring it avoids guessing how the camera is mounted.

track(): a smooth loop every LOOP s. Each new frame with a tag gives a goal: the yaw/pitch where the
tag would be centred, goal = q(frame time) - inv(J) @ [dx, dy], with q(frame time) the encoder angles
when the frame was taken (so camera lag does not make it overshoot). Between frames the targets move
towards the goal at rate gain*10 * (goal - target) (1/s), limited to MAX_RATE and MAX_ACCEL, and are
sent every LOOP. Within the deadband the goal is kept. No tag -> slow down and hold. LIMITS around
zero. Runs until `stop` is set.

(The first version jumped the target once per frame and then waited SETTLE for the motor: it moved
in jerks at about 5 Hz.)
"""
import bisect
import collections
import json
import os
import time

import numpy as np

import pkg_path  # noqa: E402,F401  (makes gimbal_control importable)
from gimbal_control import jc2804 as gh  # noqa: E402

CALIB_FILE = os.path.expanduser('~/gimbal_can/track_calib.json')
YAW, ROLL, PITCH = 1, 2, 3
AXES = (YAW, PITCH)
LIMITS = {YAW: 90.0, PITCH: 45.0}   # deg around the saved zero
CAL_STEP = 5.0                       # deg
CAL_SPEED = 20.0                     # deg/s
LOOP = 0.02                          # s, target update and send period while tracking
MAX_RATE = 60.0                      # deg/s
MAX_ACCEL = 400.0                    # deg/s^2
CAMERA_LATENCY = 0.05                # s, exposure before the frame's grab time stamp (estimate)
FOLLOW_DEG = 20.0                    # abort if a motor lags its target by more than this


def load_calibration():
    try:
        with open(CALIB_FILE) as f:
            return np.array(json.load(f)['J'], dtype=float)
    except (OSError, ValueError, KeyError):
        return None


def tag_average(cam, seconds=2.0, samples=5):
    """Mean [dx, dy] over `samples` new frames that contain a tag, or None."""
    vals, seq, end = [], cam.seq, time.monotonic() + seconds
    while time.monotonic() < end and len(vals) < samples:
        if cam.seq != seq:
            seq, tag = cam.seq, cam.tag
            if tag is not None:
                vals.append((tag['dx'], tag['dy']))
        time.sleep(0.005)
    return np.mean(vals, axis=0) if len(vals) == samples else None


def calibrate(bus, cam, log, stop, on_pos=None):
    e = tag_average(cam)
    if e is None:
        raise gh.Abort('no tag in view; hold it in front of the camera')
    if abs(e[0]) > 200 or abs(e[1]) > 120:
        raise gh.Abort(f'tag too far from the centre (dx {e[0]:.0f}, dy {e[1]:.0f}); move it closer to the cross')
    for node in (ROLL,) + AXES:
        gh.enable_hold(bus, node)
    J = np.zeros((2, 2))
    for col, node in enumerate(AXES):
        name = gh.NAMES[node]
        p0 = gh.read(bus, node)
        time.sleep(0.3)
        e0 = tag_average(cam)
        if p0 is None or e0 is None:
            raise gh.Abort(f'{name}: no motor reply or no tag before the test')
        log(f'{name}: at {p0:.2f} deg, tag dx {e0[0]:+.0f} dy {e0[1]:+.0f} px -> +{CAL_STEP:.0f} deg')
        gh.ramp(bus, node, p0, p0 + CAL_STEP, CAL_SPEED, stop)
        time.sleep(0.8)
        p1 = gh.read(bus, node)           # where it really is: a soft axis may not reach the target
        e1 = tag_average(cam)
        gh.ramp(bus, node, p0 + CAL_STEP, p0, CAL_SPEED, stop)
        if on_pos:
            on_pos(node, gh.read(bus, node))
        if e1 is None:
            raise gh.Abort(f'{name}: lost the tag during the test; put the tag nearer the centre or further away')
        if p1 is None or abs(p1 - p0) < 2.0:
            raise gh.Abort(f'{name}: moved only {p1} - {p0:.2f} deg for a +{CAL_STEP:.0f} deg command')
        J[:, col] = (e1 - e0) / (p1 - p0)
        log(f'{name}: really moved {p1 - p0:+.2f} deg; +1 deg moves the tag dx {J[0, col]:+.1f} dy {J[1, col]:+.1f} px')
        time.sleep(0.5)
    if abs(np.linalg.det(J)) < 1.0:
        raise gh.Abort(f'yaw and pitch move the tag in nearly the same direction (J={J.round(1).tolist()}); not saved')
    with open(CALIB_FILE, 'w') as f:
        json.dump({'J': J.tolist(), 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                   'note': 'px per deg; rows dx (right +), dy (up +); columns yaw, pitch'}, f, indent=1)
    for row, word in ((0, 'left/right'), (1, 'up/down')):
        main = AXES[int(np.argmax(np.abs(J[row])))]
        log(f'screen {word} is mainly {gh.NAMES[main]}')
    log(f'calibration saved to {CALIB_FILE}')


def track(bus, cam, log, stop, gain=0.4, deadband=12.0, on_pos=None):
    J = load_calibration()
    if J is None:
        raise gh.Abort('not calibrated yet; press the calibrate button first')
    Jinv = np.linalg.inv(J)
    gh.enable_hold(bus, ROLL)
    target = {node: gh.enable_hold(bus, node) for node in AXES}
    zero = {node: gh.turn_offset(target[node]) for node in AXES}   # saved zero may be at 360 after power-up
    for node in AXES:
        if abs(target[node] - zero[node]) > LIMITS[node]:
            raise gh.Abort(f'{gh.NAMES[node]} at {gh.joint_angle(target[node]):.1f} deg is outside '
                           f'+-{LIMITS[node]:.0f}; home first')
    log(f'tracking (gain {gain}, deadband {deadband:.0f} px, max {MAX_RATE:.0f} deg/s, '
        f'yaw +-{LIMITS[YAW]:.0f}, pitch +-{LIMITS[PITCH]:.0f} deg)')
    k_p = gain * 10.0                                   # 1/s: 0.4 -> time constant 0.25 s
    lo = {n: zero[n] - LIMITS[n] for n in AXES}
    hi = {n: zero[n] + LIMITS[n] for n in AXES}
    goal = dict(target)
    rate = {n: 0.0 for n in AXES}
    hist = {n: collections.deque(maxlen=int(2.0 / LOOP)) for n in AXES}   # (time, measured deg)
    seq, seen = cam.seq, None
    next_t = time.monotonic()
    while not stop.is_set():
        now = time.monotonic()
        if cam.seq != seq:
            seq, tag, stamp = cam.seq, cam.tag, cam.tag_stamp
            if tag is None:
                if seen is not False:
                    log('tag lost: holding')
                    seen = False
                goal = dict(target)
            else:
                if seen is not True:
                    log(f'tag {tag["id"]} found')
                    seen = True
                e = np.array([tag['dx'], tag['dy']])
                if np.hypot(*e) >= deadband:
                    d = -Jinv @ e
                    for k, node in enumerate(AXES):
                        q_frame = angle_at(hist[node], stamp - CAMERA_LATENCY, target[node])
                        goal[node] = float(np.clip(q_frame + d[k], lo[node], hi[node]))
        for node in AXES:
            want = float(np.clip(k_p * (goal[node] - target[node]), -MAX_RATE, MAX_RATE))
            rate[node] += float(np.clip(want - rate[node], -MAX_ACCEL * LOOP, MAX_ACCEL * LOOP))
            target[node] = float(np.clip(target[node] + rate[node] * LOOP, lo[node], hi[node]))
            pos = gh.send(bus, node, gh.absolute(target[node]))
            if pos is None:
                raise gh.Abort(f'{gh.NAMES[node]}: no reply')
            if abs(pos - target[node]) > FOLLOW_DEG:
                raise gh.Abort(f'{gh.NAMES[node]}: at {pos:.1f} deg but target {target[node]:.1f} deg')
            hist[node].append((now, pos))
            if on_pos:
                on_pos(node, pos)
        next_t += LOOP
        time.sleep(max(0.0, next_t - time.monotonic()))
    log('tracking stopped; motors holding')


def angle_at(hist, t, default):
    """Measured angle at time t, linearly interpolated in hist [(time, deg), ...]; default if empty."""
    if not hist:
        return default
    times = [h[0] for h in hist]
    i = bisect.bisect_left(times, t)
    if i == 0:
        return hist[0][1]
    if i == len(hist):
        return hist[-1][1]
    (t0, a0), (t1, a1) = hist[i - 1], hist[i]
    return a0 + (a1 - a0) * (t - t0) / (t1 - t0) if t1 > t0 else a1
