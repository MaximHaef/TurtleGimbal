#!/usr/bin/env python3
"""Estimate the IMU A mounting rotation R_BA (sensor -> base frame B) from data-collection runs.

    python3 tools/flow_predictor/imu_mounting.py data/no_paper
    python3 tools/flow_predictor/imu_mounting.py data/no_paper bags --up gyro \
        --runs chopsticks_random_s2 chopsticks_random_s3 --group chopsticks_b --out imu_a_mountings.yaml

Up (z of B) is, with --up rest (default), the accelerometer direction in the
first and last rest (assumes a level floor, averaged over the runs); with
--up gyro, the axis about which the IMU A gyro turns when the Kobuki gyro
reports a yaw rate (averaged over the runs). Use gyro when the robot may rest
tilted (rough ground). Forward is the direction in which the sensor measures
the forward acceleration dv/dt of the wheel odometry. IMU A must not be
remounted between the runs. Writes <first data_dir>/imu_a_mounting.yaml, or with
--group one entry of a file with several mountings (dataset.load_mounting).
The lever arm r_A is not estimated.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, sosfiltfilt

from dataset import _csv, find_runs, load_run, robot_clock_offset, unique_stamps

DT = 0.01         # s, common grid
CUTOFF = 1.5      # Hz. Above, the base sways at 5-10 Hz and the odometry lag is ambiguous by one sway period
MAX_LAG = 20      # samples
MAX_ANGLE = 3.0   # deg, warning limit for the checks
SETTLE, TAIL = 1.0, 0.2   # s skipped at the start / end of a rest


def rest_directions(run):
    """Unit accelerometer directions in the first and the last segment (sensor frame)."""
    out = []
    for index in (0, run['seg'].max()):
        t = run['seg_t'][run['seg'] == index]
        sel = (run['imu_t_rec'] >= t[0] + SETTLE) & (run['imu_t_rec'] <= t[-1] - TAIL)
        g = run['acc'][sel].mean(axis=0)
        out.append(g / np.linalg.norm(g))
    return out


def resample(run, kobuki_t, kobuki_w):
    """Gyro, accelerometer, odometry v and Kobuki yaw rate on a uniform grid."""
    it, imu = unique_stamps(run['imu_t'], np.concatenate([run['gyro'], run['acc']], axis=1))
    t = np.arange(max(it[0], run['odom_t'][0], kobuki_t[0]),
                  min(it[-1], run['odom_t'][-1], kobuki_t[-1]), DT)
    x = np.stack([np.interp(t, it, c) for c in imu.T], axis=1)
    return x[:, :3], x[:, 3:], np.interp(t, run['odom_t'], run['odom_v']), np.interp(t, kobuki_t, kobuki_w)


def _low(x):
    return sosfiltfilt(butter(2, CUTOFF, 'low', fs=1.0 / DT, output='sos'), x, axis=0)


def regression(gyro, acc, v, w_kobuki, up):
    """Regressors and accelerometer of one run, low-passed, with the Kobuki lag removed.

    Returns (X, Y, lag [s], yaw axis of the gyro in the sensor frame).
    """
    w = gyro @ up
    best = max((np.corrcoef(w[MAX_LAG:-MAX_LAG], np.roll(w_kobuki, -n)[MAX_LAG:-MAX_LAG])[0, 1], n)
               for n in range(0, MAX_LAG))
    lag = best[1]                                    # Kobuki signals are `lag` samples late
    v, w_kobuki = np.roll(v, -lag), np.roll(w_kobuki, -lag)
    vl, wl, al = _low(v), _low(w), _low(acc)
    X = np.stack([np.gradient(vl, DT), vl * wl, np.gradient(wl, DT), wl ** 2, np.ones_like(wl)], axis=1)
    axis = np.linalg.lstsq(w_kobuki[:, None], gyro, rcond=None)[0][0]
    s = slice(200, -200)                             # filter edges
    return X[s], al[s], lag * DT, axis / np.linalg.norm(axis)


def rotation(up, forward):
    """R_BA with rows x (forward), y (left), z (up) of B in the sensor frame."""
    z = up / np.linalg.norm(up)
    x = forward - z * (forward @ z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def estimate(runs, kobuki, up_from='rest'):
    """runs: load_run dicts in the sensor frame; kobuki: [(t, w)] per run. Returns (R_BA, checks).

    up_from: 'rest' (gravity at rest) or 'gyro' (gyro axis that turns with the Kobuki yaw rate).
    """
    if up_from not in ('rest', 'gyro'):
        raise ValueError(f'unknown up_from {up_from!r}')
    rest = [np.mean(rest_directions(r), axis=0) for r in runs]
    up = np.mean(rest, axis=0)
    up /= np.linalg.norm(up)
    regs = [regression(*resample(r, *k), up) for r, k in zip(runs, kobuki)]
    if up_from == 'gyro':
        axes = [a if a @ up > 0 else -a for a in (r[3] for r in regs)]
        up = np.mean(axes, axis=0)
        up /= np.linalg.norm(up)
    coef = np.linalg.lstsq(np.concatenate([r[0] for r in regs]),
                           np.concatenate([r[1] for r in regs]), rcond=None)[0]
    R = rotation(up, coef[0])
    checks = {'up_from': up_from, 'forward_gain': float(R[0] @ coef[0]), 'runs': []}   # gain 1: dv/dt and acc agree
    for r, g, (X, Y, lag, axis) in zip(runs, rest, regs):
        f = np.linalg.lstsq(X, Y, rcond=None)[0][0]
        checks['runs'].append({'run': r['name'], 'up_deviation_deg': angle(g, up),
                               'forward_deviation_deg': angle(rotation(up, f)[0], R[0]),
                               'gyro_yaw_axis_vs_up_deg': angle(axis, up),
                               'kobuki_lag_s': float(lag)})
    return R, checks


def warnings(checks):
    out = []
    if abs(checks['forward_gain'] - 1.0) > 0.2:
        out.append(f'forward gain {checks["forward_gain"]:.2f} is far from 1')
    for c in checks['runs']:
        for key in ('up_deviation_deg', 'forward_deviation_deg', 'gyro_yaw_axis_vs_up_deg'):
            if c[key] > MAX_ANGLE:
                out.append(f'{c["run"]}: {key} = {c[key]:.1f} (limit {MAX_ANGLE:g})')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('data_dir', nargs='+', help='one or more directories with run directories')
    p.add_argument('--runs', nargs='+', help='runs to use (default: all)')
    p.add_argument('--up', choices=['rest', 'gyro'], default='rest',
                   help='z of B from gravity at rest, or from the gyro turn axis (rough ground)')
    p.add_argument('--group', help='write this mounting as group GROUP into --out (file with several mountings)')
    p.add_argument('--out', help='default <first data_dir>/imu_a_mounting.yaml')
    a = p.parse_args(argv)
    if a.group and not a.out:
        raise SystemExit('--group needs --out')

    names = a.runs or sorted(d.name for dd in a.data_dir for d in Path(dd).iterdir()
                             if (d / 'metadata.yaml').exists())
    dirs = find_runs(a.data_dir, names)
    kobuki = []
    for d in dirs:
        k = _csv(d, 'sensors_imu_data').sort_values('t_stamp', kind='stable')
        kobuki.append((k['t_stamp'].to_numpy() - robot_clock_offset(d), k['gyro_z'].to_numpy()))
    R, checks = estimate([load_run(d) for d in dirs], kobuki, a.up)

    print('R_BA (rows: x forward, y left, z up of B in the sensor frame)')
    print(np.array2string(R, precision=4, suppress_small=True))
    print(f'forward gain (accelerometer / odometry dv/dt) {checks["forward_gain"]:.3f}')
    for c in checks['runs']:
        print(f'{c["run"]}: up {c["up_deviation_deg"]:.2f} deg, forward {c["forward_deviation_deg"]:.2f} deg '
              f'from the joint estimate; gyro yaw axis vs up {c["gyro_yaw_axis_vs_up_deg"]:.2f} deg; '
              f'Kobuki lag {c["kobuki_lag_s"] * 1e3:.0f} ms')
    for w in warnings(checks):
        print(f'WARNING: {w}')

    out = Path(a.out) if a.out else Path(a.data_dir[0]) / 'imu_a_mounting.yaml'
    if a.group:
        doc = yaml.safe_load(out.read_text()) if out.exists() else {}
        doc = doc if 'groups' in doc else {'groups': {}}
        doc['groups'][a.group] = {'runs': [d.name for d in dirs], 'R_BA': R.tolist(), 'checks': checks}
    else:
        doc = {'R_BA': R.tolist(), 'checks': checks}
    with open(out, 'w') as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    print(out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
