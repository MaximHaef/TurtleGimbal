"""AprilTag tracking with yaw (ID1) and pitch (ID3); roll (ID2) is only held.

calibrate(): moves yaw, then pitch, +CAL_STEP deg and back, and measures how far the tag moves on
the screen. This gives J (2x2, px per deg): [dx, dy] change = J @ [yaw, pitch] change, with dx + =
right and dy + = up on the screen. Measuring it avoids guessing how the camera is mounted.

track(): for every new camera frame with a tag, move yaw/pitch by -gain * inv(J) @ [dx, dy], limited
per frame and to LIMITS around zero. No tag -> hold. Runs until `stop` is set.
"""
import json
import os
import time

import numpy as np

import gimbal_home as gh

CALIB_FILE = os.path.expanduser('~/gimbal_can/track_calib.json')
YAW, ROLL, PITCH = 1, 2, 3
AXES = (YAW, PITCH)
LIMITS = {YAW: 90.0, PITCH: 45.0}   # deg around the saved zero
CAL_STEP = 5.0                       # deg
CAL_SPEED = 20.0                     # deg/s
MAX_STEP = 3.0                       # deg per correction
SETTLE = 0.12                        # s: after a move, use only frames read this much later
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
    log(f'tracking (gain {gain}, deadband {deadband:.0f} px, yaw +-{LIMITS[YAW]:.0f}, pitch +-{LIMITS[PITCH]:.0f} deg)')
    seq, seen, moved_at = cam.seq, None, 0.0
    while not stop.is_set():
        if cam.seq == seq:
            time.sleep(0.003)
            continue
        seq, tag = cam.seq, cam.tag
        if cam.tag_stamp < moved_at + SETTLE:
            continue    # this frame was taken before the last move had finished: acting on it overshoots
        if tag is None:
            if seen is not False:
                log('tag lost: holding')
                seen = False
            continue
        if seen is not True:
            log(f'tag {tag["id"]} found')
            seen = True
        e = np.array([tag['dx'], tag['dy']])
        if np.hypot(*e) < deadband:
            continue
        step = np.clip(-gain * Jinv @ e, -MAX_STEP, MAX_STEP)
        moved_at = time.monotonic()
        for k, node in enumerate(AXES):
            new = float(np.clip(target[node] + step[k], zero[node] - LIMITS[node], zero[node] + LIMITS[node]))
            if new == target[node]:
                continue
            target[node] = new
            pos = gh.send(bus, node, gh.absolute(new))
            if pos is None:
                raise gh.Abort(f'{gh.NAMES[node]}: no reply')
            if abs(pos - new) > FOLLOW_DEG:
                raise gh.Abort(f'{gh.NAMES[node]}: at {pos:.1f} deg but target {new:.1f} deg')
            if on_pos:
                on_pos(node, pos)
    log('tracking stopped; motors holding')
