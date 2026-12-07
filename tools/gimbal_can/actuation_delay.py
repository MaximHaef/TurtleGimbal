#!/usr/bin/env python3
"""Actuation delay T_a per joint: the time shift from the setpoint q_ref to the measured joint angle.

    python3 actuation_delay.py stab_1204_153012.csv [more.csv ...]      # imu_stab.py logs
    python3 actuation_delay.py --bag <bag folder> [...]                  # gimbal_control bags

T_a is what gimbal_control's `actuation_delay` needs (gimbal.yaml, Paper_changes.md §11): the
prediction is taken at t + T_a, t = the tick that sends the setpoint. For each joint that moved,
the measured angle q(t) is compared with the setpoint shifted by d, q_ref(t - d), and the d with
the smallest rms difference is reported (1 ms grid). The measured angle is the motor's reply to a
command, so it is the position when that command arrived.

CSV columns (imu_stab.py): t, target_<joint>, meas_<joint> in deg. Bag: /gimbal/control_state
(GimbalControlState q_ref, q in rad; needs rosbag2_py, i.e. a sourced ROS 2). Read only: does not
touch CAN or the motors.
"""
import argparse
import csv
import sys

import numpy as np

JOINTS = ('yaw', 'pitch', 'roll')
MIN_RANGE_DEG = 2.0      # a joint whose setpoint moved less than this is skipped
MAX_DELAY = 0.2          # s


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows or 't' not in rows[0]:
        raise SystemExit(f'{path}: not an imu_stab CSV (no column t)')
    t = np.array([float(r['t']) for r in rows])
    out = {}
    for j in JOINTS:
        if f'target_{j}' in rows[0]:
            out[j] = (np.array([float(r[f'target_{j}']) for r in rows]),
                      np.array([float(r[f'meas_{j}']) for r in rows]))
    return t, out


def read_bag(path):
    import rosbag2_py
    from gimbal_interfaces.msg import GimbalControlState
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path), rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/gimbal/control_state']))
    t, ref, q = [], [], []
    while reader.has_next():
        _, data, _ = reader.read_next()
        m = deserialize_message(data, GimbalControlState)
        t.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        ref.append(np.degrees(m.q_ref))
        q.append(np.degrees(m.q))
    if not t:
        raise SystemExit(f'{path}: no /gimbal/control_state messages')
    t, ref, q = np.array(t), np.array(ref), np.array(q)
    return t - t[0], {j: (ref[:, i], q[:, i]) for i, j in enumerate(JOINTS)}


def best_delay(t, ref, meas):
    """(delay s, rms deg at that delay, rms deg at 0)."""
    ok = np.isfinite(ref) & np.isfinite(meas)
    t, ref, meas = t[ok], ref[ok], meas[ok]
    delays = np.arange(0.0, MAX_DELAY + 1e-9, 0.001)
    inside = t >= t[0] + MAX_DELAY
    rms = np.array([np.sqrt(np.mean((meas[inside] - np.interp(t[inside] - d, t, ref)) ** 2)) for d in delays])
    k = int(np.argmin(rms))
    return delays[k], rms[k], rms[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='*', help='imu_stab CSV logs')
    p.add_argument('--bag', nargs='+', default=[], help='bag folders with /gimbal/control_state')
    a = p.parse_args(argv)
    if not a.files and not a.bag:
        p.error('give CSV files or --bag')
    found = {j: [] for j in JOINTS}
    for path, reader in [(f, read_csv) for f in a.files] + [(b, read_bag) for b in a.bag]:
        t, joints = reader(path)
        for j, (ref, meas) in joints.items():
            span = np.nanmax(ref) - np.nanmin(ref)
            if span < MIN_RANGE_DEG:
                continue
            d, rms, rms0 = best_delay(t, ref, meas)
            found[j].append(d)
            edge = '  (at the search limit!)' if d >= MAX_DELAY - 1e-9 else ''
            print(f'{path}: {j:5s} setpoint range {span:5.1f} deg  T_a {d * 1e3:5.0f} ms  '
                  f'rms {rms:.2f} deg (at 0 ms: {rms0:.2f}){edge}')
    print()
    for j in JOINTS:
        if found[j]:
            print(f'{j:5s} median T_a {np.median(found[j]) * 1e3:.0f} ms over {len(found[j])} run(s)')
        else:
            print(f'{j:5s} not moved by more than {MIN_RANGE_DEG:.0f} deg in any run')
    return 0


if __name__ == '__main__':
    sys.exit(main())
