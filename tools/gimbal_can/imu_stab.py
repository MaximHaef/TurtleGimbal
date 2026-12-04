"""Gimbal stabilisation from IMU A: kinematic feedforward of eq. (10), no camera feedback.

Every PERIOD the IMU A base rate, rotated from the robot frame B into the gimbal base frame G
(imu_a.GIMBAL_YAW_IN_B_DEG), goes through the gimbal kinematics
(src/gimbal_control/gimbal_control/kinematics.py). Only the enabled joints move; their rates solve
J_e q̇_e = -ω_B in the damped least-squares sense, q̇_e = -J_e#_λ ω_B, with J_e the columns of
J^B_ω for the enabled joints (with all three enabled this is q̇_ff of eq. 10). Disabled joints are
held where they are. The motors run in position mode (the only mode verified on this hardware):
each target moves by q̇ · dt per period, i.e. the joints follow the commanded rates.

Limits per joint (deg around the saved zero) and one rate limit (deg/s). Roll is kept well away from
±90° (the singularity of the yaw -> roll -> pitch gimbal). If IMU A stops (no sample for 0.2 s) the
targets are held. Stop (button / Ctrl-C) holds the current targets. Emergency stop = cut the 12 V.

Expect slow drift: this integrates the base gyro, so gyro bias and timing errors accumulate. Camera
feedback (e_R, Task 8) removes drift in the final controller. Measured on 2026-12-04 (yaw only):
about 60 ms from base motion to joint motion.

    python3 imu_stab.py --axes yaw pitch roll [--max-rate 60]     # stand-alone, Ctrl-C to stop
The web page gimbal_web.py has the same in the section "IMU 穩定".
"""
import time

import numpy as np

import gimbal_home as gh
from imu_a import JOINT_SIGNS, NODE_OF  # also makes gimbal_control importable
from gimbal_control.kinematics import PITCH, ROLL, YAW, GimbalKinematics, damped_pinv

PERIOD = 0.02           # s
LAMBDA = 0.01           # damping of J#_λ; matters only near the singularity, which the limits avoid
FOLLOW_DEG = 15.0       # abort if a motor lags its target by more than this
START_DEG = 10.0        # a held (disabled) joint must start within this of zero
LOG_EVERY = 2.0         # s
NAMES = ('yaw', 'pitch', 'roll')
DEFAULT_LIMITS = {'yaw': 45.0, 'pitch': 30.0, 'roll': 20.0}
MAX_LIMITS = {'yaw': 90.0, 'pitch': 45.0, 'roll': 30.0}


def stabilize(bus, imu, log, stop, axes=('yaw',), limits=None, max_rate=60.0, on_pos=None,
              period=PERIOD, csv_path=None):
    """Run until `stop` is set. bus: CAN bus for gimbal_home.send; imu: object with omega_B().

    axes: joints to move, any of 'yaw', 'pitch', 'roll'. limits: deg per joint name.
    csv_path: optional file, one row per period: t, base rate in G x y z (deg/s), commanded joint rates,
    joint targets and measured joint angles (deg, deg/s; order yaw, pitch, roll).
    """
    limits = dict(DEFAULT_LIMITS, **(limits or {}))
    idx = [NAMES.index(a) for a in axes]          # q indices of the enabled joints
    if not idx or len(set(idx)) != len(idx):
        raise gh.Abort(f'axes must be a non-empty subset of {NAMES}, got {axes}')
    for name in NAMES:
        if not 0 < limits[name] <= MAX_LIMITS[name]:
            raise gh.Abort(f'{name} limit must be in (0, {MAX_LIMITS[name]:.0f}] deg')
    if not 0 < max_rate <= 90:
        raise gh.Abort('max_rate must be in (0, 90] deg/s')
    lim = np.array([limits[n] for n in NAMES])
    sign = np.array(JOINT_SIGNS, dtype=float)
    node = [NODE_OF[i] for i in range(3)]
    kin = GimbalKinematics('yaw_roll_pitch')

    # Enable all three where they are (roll first: it is the unbalanced one).
    raw = {}
    for i in (ROLL, PITCH, YAW):
        raw[i] = gh.enable_hold(bus, node[i])
    zero = np.array([gh.turn_offset(raw[i]) for i in range(3)])
    target = np.array([sign[i] * (raw[i] - zero[i]) for i in range(3)])    # joint angles, deg
    for i in range(3):
        bound = lim[i] if i in idx else START_DEG
        if abs(target[i]) > bound:
            raise gh.Abort(f'{NAMES[i]} at {target[i]:.1f} deg (allowed ±{bound:.0f}); home first')
    if omega_or_none(imu) is None:
        raise gh.Abort('no IMU A samples')
    log(f'IMU stabilisation on: {", ".join(NAMES[i] + f" ±{lim[i]:.0f}" for i in idx)} deg, '
        f'max {max_rate:.0f} deg/s; held: {", ".join(NAMES[i] for i in range(3) if i not in idx) or "none"}')

    csv = open(csv_path, 'w') if csv_path else None
    if csv:
        csv.write('t,wx,wy,wz,' + ','.join(f'{k}_{n}' for k in ('rate', 'target', 'meas') for n in NAMES) + '\n')
        log(f'logging to {csv_path}')
    t_prev = t_start = time.monotonic()
    next_log, stale, at_limit, peak_base, peak_rate = t_prev + LOG_EVERY, False, set(), 0.0, 0.0
    meas = target.copy()
    try:
        while not stop.is_set():
            now = time.monotonic()
            dt = min(now - t_prev, 0.1)
            t_prev = now
            omega = omega_or_none(imu)
            rate = np.zeros(3)
            if omega is None:
                if not stale:
                    log('IMU A: no samples, holding')
                    stale = True
            else:
                if stale:
                    log('IMU A back')
                    stale = False
                J = kin.jacobian(np.radians(target))
                rate[idx] = np.degrees(-damped_pinv(J[:, idx], LAMBDA) @ omega)
                rate = np.clip(rate, -max_rate, max_rate)
                peak_base = max(peak_base, float(np.degrees(np.linalg.norm(omega))))
                peak_rate = max(peak_rate, float(np.abs(rate).max()))
            new = np.clip(target + rate * dt, -lim, lim)
            hit = {NAMES[i] for i in idx if abs(new[i]) >= lim[i]}
            if hit != at_limit:
                log(f'at the limit: {", ".join(sorted(hit))}' if hit else 'back inside the limits')
                at_limit = hit
            target = new
            for i in idx:
                cmd = zero[i] + sign[i] * target[i]
                pos = gh.send(bus, node[i], gh.absolute(cmd))
                if pos is None:
                    raise gh.Abort(f'{NAMES[i]}: no reply')
                if abs(pos - cmd) > FOLLOW_DEG:
                    raise gh.Abort(f'{NAMES[i]}: at {sign[i] * (pos - zero[i]):.1f} deg but target {target[i]:.1f} deg')
                meas[i] = sign[i] * (pos - zero[i])
                if on_pos:
                    on_pos(node[i], pos)
            if csv:
                w = np.degrees(omega) if omega is not None else np.full(3, np.nan)
                csv.write(f'{now - t_start:.4f},' + ','.join(f'{x:.3f}' for x in (*w, *rate, *target, *meas)) + '\n')
            if now >= next_log:
                log(' '.join(f'{NAMES[i]} {target[i]:+6.1f}' for i in idx) +
                    f' deg; last {LOG_EVERY:.0f} s: base up to {peak_base:5.1f} deg/s, joints up to {peak_rate:5.1f} deg/s')
                next_log, peak_base, peak_rate = now + LOG_EVERY, 0.0, 0.0
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    finally:
        if csv:
            csv.close()
    log('IMU stabilisation stopped at ' + ' '.join(f'{NAMES[i]} {target[i]:+.1f}' for i in idx) +
        ' deg; motors holding')


def omega_or_none(imu):
    """Base rate in the gimbal base frame G (ImuA.omega_G); objects without it give omega_B."""
    try:
        return imu.omega_G() if hasattr(imu, 'omega_G') else imu.omega_B()
    except Exception:
        return None


def main():
    import argparse
    import threading

    import can

    from imu_a import DEFAULT_CALIBRATION, ImuA
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--axes', nargs='+', default=['yaw'], choices=NAMES)
    for n in NAMES:
        p.add_argument(f'--{n}-limit', type=float, default=DEFAULT_LIMITS[n], help=f'deg (default {DEFAULT_LIMITS[n]:.0f})')
    p.add_argument('--max-rate', type=float, default=60.0, help='deg/s (default 60)')
    p.add_argument('--calibration', default=DEFAULT_CALIBRATION)
    p.add_argument('--csv', default='')
    a = p.parse_args()
    imu = ImuA(calibration=a.calibration)
    time.sleep(0.5)
    bus = can.Bus(interface='socketcan', channel='can0')
    stop = threading.Event()
    try:
        stabilize(bus, imu, print, stop, axes=a.axes, max_rate=a.max_rate, csv_path=a.csv or None,
                  limits={n: getattr(a, f'{n}_limit') for n in NAMES})
    except gh.Abort as e:
        print(f'ABORT: {e}. Motors keep holding their last target; cut 12 V to release.')
    except KeyboardInterrupt:
        print('\nstopped by Ctrl-C. Motors keep holding their last target.')
    finally:
        imu.stop()
        bus.shutdown()


if __name__ == '__main__':
    main()
