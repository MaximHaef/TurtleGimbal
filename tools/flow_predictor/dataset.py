"""Training windows for the flow-matching predictor from data-collection runs.

One window per /base_command stamp t_k, the instant the predictor node uses:

    context   C_k = (last L commands, v at t_k, last H IMU A gyro samples), all with stamp <= t_k
    phys      angular velocity of the physical rollout (eq. 6) with u_k held, at t_k + j*dt, j = 1..F
    target    IMU A gyro at t_k + j*dt, base frame B
    residual  target - phys, (F, 3) [rad/s]

The accelerometer is not used here (Paper_changes.md 6); load_run still reads it
for imu_mounting.py.

IMU A is stamped by the gimbal Pi, commands and odometry by the robot Pi. The
stamps are compared directly, so the Pis must be chrony-synced (check_bag.py).

A run directory is a bag directory with the CSV files of export_bag.py in export/.
"""
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from layers import context_dim, pack_context

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src' / 'gimbal_predictor'))
from gimbal_predictor.physical_model import rollout  # noqa: E402

CHANNELS = ['wx', 'wy', 'wz']


@dataclass
class WindowConfig:
    """Window settings. dt, horizon, history and cmd_history are training settings
    (ARCHITECTURE.md 5.3 keeps them TBD)."""
    dt: float = 0.01              # s, spacing of the predicted samples
    horizon: int = 20             # F
    history: int = 30             # H, IMU A samples
    cmd_history: int = 15         # L, /base_command messages (50 Hz)
    tau_v: float = 0.0            # s, see default_config
    tau_omega: float = 0.0        # s
    state_timeout: float = 0.1    # s, oldest odometry sample used for v
    max_imu_gap: float = 0.03     # s, windows with a larger IMU A gap are dropped
    max_cmd_gap: float = 0.05     # s, same for /base_command

    @property
    def context_dim(self):
        return context_dim(self.history, u_dim=2 * self.cmd_history + 1, omega_dim=3)

    def to_dict(self):
        return asdict(self)


def default_config(**kw):
    """WindowConfig with tau_v, tau_omega and state_timeout from gimbal.yaml."""
    with open(REPO / 'src' / 'gimbal_bringup' / 'config' / 'gimbal.yaml') as f:
        p = yaml.safe_load(f)['predictor']['ros__parameters']
    return WindowConfig(**{**{k: p[k] for k in ('tau_v', 'tau_omega', 'state_timeout')}, **kw})


# ---------------------------------------------------------------- loading

def _csv(run_dir, name):
    path = Path(run_dir) / 'export' / f'{name}.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} missing, run: python3 tools/excitation/export_bag.py {run_dir}')
    return pd.read_csv(path)


CLOCK_JUMP = 1.0   # s, a larger robot Pi clock offset is a clock error and is corrected


def robot_clock_offset(run_dir):
    """Offset of the robot Pi clock against the gimbal Pi clock [s] if it is a clock error, else 0.

    Both stamps are compared with the bag receive time `t` (gimbal Pi): stamp - t is
    the clock offset minus the network latency, and its maximum is the offset at
    minimal latency. An offset above CLOCK_JUMP (robot Pi not synced, e.g.
    chopsticks_random_s2) is returned so that load_run can subtract it; a small
    offset of a synced run is left alone (0).
    """
    imu, odom = _csv(run_dir, 'gimbal_imu_a'), _csv(run_dir, 'odom')
    c = float((odom['t_stamp'] - odom['t']).max() - (imu['t_stamp'] - imu['t']).max())
    return c if abs(c) > CLOCK_JUMP else 0.0


def load_run(run_dir, R_BA=None):
    """Arrays of one run. Times are header stamps [s] on the gimbal Pi clock, except the segment times.

    R_BA: (3, 3) rotation from the sensor frame of IMU A to B; None keeps the sensor frame.
    Robot Pi stamps (/base_command, /odom) are corrected by robot_clock_offset.
    """
    run_dir = Path(run_dir)
    imu, cmd, odom = (_csv(run_dir, n) for n in ('gimbal_imu_a', 'base_command', 'odom'))
    seg = _csv(run_dir, 'excitation_segment')
    imu, cmd, odom = (d.sort_values('t_stamp', kind='stable') for d in (imu, cmd, odom))
    clock = robot_clock_offset(run_dir)
    gyro = imu[['gyro_x', 'gyro_y', 'gyro_z']].to_numpy()
    acc = imu[['acc_x', 'acc_y', 'acc_z']].to_numpy()
    if R_BA is not None:
        R = np.asarray(R_BA, dtype=float)
        gyro, acc = gyro @ R.T, acc @ R.T
    return {'name': run_dir.name,
            'imu_t': imu['t_stamp'].to_numpy(), 'imu_t_rec': imu['t'].to_numpy(),
            'gyro': gyro, 'acc': acc,
            'cmd_t': cmd['t_stamp'].to_numpy() - clock, 'cmd_t_rec': cmd['t'].to_numpy(),
            'u': cmd[['v', 'w']].to_numpy(),
            'odom_t': odom['t_stamp'].to_numpy() - clock, 'odom_v': odom['v'].to_numpy(),
            'seg_t': seg['t'].to_numpy(), 'seg': seg['data'].to_numpy(), 'robot_clock_offset': clock}


def load_mounting(path):
    """Mounting from a YAML file of imu_mounting.py.

    A file with one mounting gives R_BA (3, 3), used for every run. A file with
    groups (`imu_mounting.py --group`) gives {run directory name: R_BA}, for data
    in which IMU A moved between runs (see mounting_for).
    """
    with open(path) as f:
        doc = yaml.safe_load(f)
    if 'groups' in doc:
        out = {}
        for name, g in doc['groups'].items():
            for run in g['runs']:
                if run in out:
                    raise ValueError(f'{path}: run {run} is in more than one group')
                out[run] = np.array(g['R_BA'], dtype=float)
        return out
    return np.array(doc['R_BA'], dtype=float)


def mounting_for(mounting, run_name):
    """R_BA of one run: `mounting` is None, one (3, 3) rotation, or {run name: R_BA}."""
    if not isinstance(mounting, dict):
        return mounting
    if run_name not in mounting:
        raise ValueError(f'no IMU A mounting for run {run_name} (known: {sorted(mounting)})')
    return np.asarray(mounting[run_name], dtype=float)


def checkpoint_mounting(ck, override=None):
    """Mounting to load a checkpoint's runs with: a --mounting file if given, else the
    checkpoint's per-run table, else its single R_BA."""
    if override:
        return load_mounting(override)
    m = ck.get('mounting')
    if isinstance(m, dict):
        return {k: np.asarray(v, dtype=float) for k, v in m.items()}
    return np.asarray(ck['R_BA'], dtype=float)


def mounting_to_list(mounting):
    """JSON/YAML-friendly copy of a mounting (for checkpoints)."""
    if isinstance(mounting, dict):
        return {k: np.asarray(v, dtype=float).tolist() for k, v in mounting.items()}
    return np.asarray(mounting, dtype=float).tolist()


# ---------------------------------------------------------------- windows

def unique_stamps(t, x):
    """Strictly increasing stamps; of samples with the same stamp the last one is kept."""
    keep = np.append(np.diff(t) > 0, True)
    return t[keep], x[keep]


def _interp(tq, t, x):
    return np.stack([np.interp(tq, t, c) for c in x.T], axis=-1)


def _gap_before(t, limit):
    """Number of gaps larger than limit up to each sample (gaps in i..j: c[j] - c[i])."""
    return np.concatenate([[0], np.cumsum(np.diff(t) > limit)])


def make_windows(run, cfg):
    """Dict of arrays, first axis = window; `dropped` counts the rejected commands per reason."""
    F, H, L = cfg.horizon, cfg.history, cfg.cmd_history
    t_k, t_end = run['cmd_t'], run['cmd_t'] + F * cfg.dt
    k = np.arange(len(t_k))
    it, ot = run['imu_t'], run['odom_t']
    i_last = np.searchsorted(it, t_k, side='right') - 1     # newest IMU A sample at or before t_k
    i_next = np.searchsorted(it, t_end, side='left')        # first one at or after the last target
    o_last = np.searchsorted(ot, t_k, side='right') - 1

    active = run['seg_t'][run['seg'] >= 0]
    imu_gaps = _gap_before(it, cfg.max_imu_gap)
    cmd_gaps = _gap_before(t_k, cfg.max_cmd_gap)
    reasons = {
        'outside the sequence': (run['cmd_t_rec'] < active[0]) | (run['cmd_t_rec'] > active[-1]),
        'run too short': (k < L - 1) | (i_last < H - 1) | (i_next >= len(it)) | (o_last < 0)}
    i0 = np.clip(i_last - H + 1, 0, None)
    reasons['IMU gap'] = (imu_gaps[np.clip(i_next, 0, len(it) - 1)] > imu_gaps[i0]) \
        | (t_k - it[np.clip(i_last, 0, None)] > cfg.max_imu_gap)
    reasons['command gap'] = cmd_gaps > cmd_gaps[np.clip(k - L + 1, 0, None)]
    reasons['old odometry'] = t_k - ot[np.clip(o_last, 0, None)] > cfg.state_timeout

    ok, dropped = np.ones(len(t_k), bool), {}
    for name, bad in reasons.items():
        dropped[name] = int(np.sum(ok & bad))
        ok &= ~bad
    k, i_last, o_last = k[ok], i_last[ok], o_last[ok]
    t_k = t_k[ok]

    gyro = run['gyro']
    imu_hist = gyro[i_last[:, None] + np.arange(-H + 1, 1)]          # oldest first
    u_hist = run['u'][k[:, None] + np.arange(-L + 1, 1)]
    u, v0, w0 = run['u'][k], run['odom_v'][o_last], run['gyro'][i_last, 2]

    phys = np.empty((len(k), F, 3))
    for n in range(len(k)):
        phys[n] = rollout(v0[n], w0[n], u[n, 0], u[n, 1], cfg.tau_v, cfg.tau_omega, cfg.dt, F)[2]

    tq = t_k[:, None] + cfg.dt * np.arange(1, F + 1)
    target = _interp(tq, *unique_stamps(it, gyro))

    # command held over the whole horizon (a change during it cannot be known at t_k)
    change = np.concatenate([[0], np.cumsum(np.any(np.diff(run['u'], axis=0) != 0, axis=1))])
    k_end = np.searchsorted(run['cmd_t'], t_k + F * cfg.dt, side='right') - 1
    cmd_const = change[k_end] == change[k]

    return {'t': t_k, 'u_hist': u_hist, 'v': v0, 'imu_hist': imu_hist, 'phys': phys,
            'target': target, 'cmd_const': cmd_const, 'dropped': dropped}


class ResidualDataset(Dataset):
    """Windows of one or more runs. Items are (residual (F, 3), context (d_c,)), float32."""

    def __init__(self, run_dirs, R_BA, cfg, verbose=False):
        """R_BA: one rotation for all runs, or {run name: R_BA} (load_mounting with groups)."""
        parts = []
        for d in run_dirs:
            run = load_run(d, mounting_for(R_BA, Path(d).name))
            w = make_windows(run, cfg)
            if verbose:
                drops = ', '.join(f'{n} {name}' for name, n in w['dropped'].items() if n)
                clock = (f', robot Pi clock corrected by {-run["robot_clock_offset"]:+.3f} s'
                         if run['robot_clock_offset'] else '')
                print(f'{run["name"]}: {len(w["t"])} windows, dropped: {drops or "none"}{clock}')
            parts.append(w)
        self.run_dirs = [str(d) for d in run_dirs]
        self.cfg = cfg
        cat = lambda key: torch.as_tensor(np.concatenate([p[key] for p in parts]))  # noqa: E731
        f32 = lambda key: cat(key).float()                                          # noqa: E731
        self.phys, self.target = f32('phys'), f32('target')
        self.residual = (cat('target') - cat('phys')).float()
        u_v = torch.cat([f32('u_hist').flatten(1), f32('v')[:, None]], dim=1)
        imu_hist = f32('imu_hist')
        self.context = pack_context(u_v, imu_hist)
        self.last_imu = imu_hist[:, -1]
        self.cmd_const = cat('cmd_const')
        self.run_id = torch.cat([torch.full((len(p['t']),), i) for i, p in enumerate(parts)])

    def __len__(self):
        return len(self.context)

    def __getitem__(self, i):
        return self.residual[i], self.context[i]


def find_runs(data_dirs, names):
    """Run directories, one per name, searched in one or more data directories.

    A name is the full directory name, the start of it up to an underscore
    ('chopsticks_random_s4' for chopsticks_random_s4_20261205_2003), or a unique part
    of it ('s1'). A name that matches more than one run is an error.
    """
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [data_dirs]
    dirs = sorted((d for dd in data_dirs for d in Path(dd).iterdir() if (d / 'metadata.yaml').exists()),
                  key=lambda d: d.name)
    out = []
    for name in names:
        hits = [d for d in dirs if name == d.name]
        hits = hits or [d for d in dirs if d.name.startswith(name + '_')]
        hits = hits or [d for d in dirs if name in d.name.split('_')]
        if len(hits) != 1:
            raise ValueError(f'run {name!r}: {len(hits)} matches in {[str(d) for d in data_dirs]} '
                             f'({[d.name for d in (hits or dirs)]})')
        out.append(hits[0])
    return out


def split_runs(data_dirs, train, val, test):
    """{split: run dirs}. Split by run, because neighbouring windows of a run overlap."""
    splits = {'train': find_runs(data_dirs, train), 'val': find_runs(data_dirs, val),
              'test': find_runs(data_dirs, test)}
    used = [d for dirs in splits.values() for d in dirs]
    if len(set(used)) != len(used):
        raise ValueError('a run is used in more than one split (or twice in one)')
    return splits
