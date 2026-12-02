"""Windows, mounting estimate, training step and metrics on synthetic runs.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tools/flow_predictor -p no:cacheprovider
"""
import argparse

import numpy as np
import pytest
import torch

import dataset as dsm
from dataset import GRAVITY, ResidualDataset, WindowConfig, make_windows, split_runs
from evaluate import coverage, crps, ideal_coverage
from imu_mounting import estimate, rotation, warnings
from train import build_model, fit

CFG = WindowConfig(tau_v=0.094, tau_omega=0.12, acc_lowpass=0.0)
T0 = 1000.0


def signals(t):
    """Smooth base motion: v, dv/dt, w, dw/dt."""
    s, c = np.sin, np.cos
    return (0.15 * s(0.8 * t) + 0.05 * s(2.1 * t), 0.12 * c(0.8 * t) + 0.105 * c(2.1 * t),
            0.8 * s(0.5 * t) + 0.3 * s(1.7 * t), 0.4 * c(0.5 * t) + 0.51 * c(1.7 * t))


def imu_truth(t):
    v, dv, w, _ = signals(t)
    z = np.zeros_like(t)
    return np.stack([z, z, w], 1), np.stack([dv, v * w, z + GRAVITY], 1)


def make_run(duration=60.0, rest=0.0, R_BA=np.eye(3), name='run_s1'):
    """Run in the load_run format. With `rest`, the robot stands still at the start and the end."""
    it, ct, ot = (np.arange(0, duration, d) for d in (0.01, 0.02, 0.02))
    move = lambda t: (t >= rest) & (t < duration - rest)                    # noqa: E731
    gyro, acc = imu_truth(it)
    still = ~move(it)
    gyro[still], acc[still] = 0.0, [0.0, 0.0, GRAVITY]
    v_o = np.where(move(ot), signals(ot)[0], 0.0)
    u = np.stack([np.floor(ct) % 3 * 0.05, np.floor(ct / 1.5) % 2 * 0.4], 1)
    seg_t = np.arange(0, duration, 0.05)
    seg = np.where(seg_t < rest, 0, np.where(seg_t < duration - rest, 1, 2)) if rest else np.zeros(len(seg_t), int)
    return {'name': name, 'imu_t': T0 + it, 'imu_t_rec': it, 'gyro': gyro @ R_BA, 'acc': acc @ R_BA,
            'cmd_t': T0 + ct, 'cmd_t_rec': ct, 'u': u, 'odom_t': T0 + ot, 'odom_v': v_o,
            'seg_t': seg_t, 'seg': seg}


def test_context_has_no_lookahead():
    run = make_run()
    ref = make_windows(run, CFG)
    n = 500
    t_k = ref['t'][n]
    for key, t in (('gyro', 'imu_t'), ('acc', 'imu_t'), ('u', 'cmd_t'), ('odom_v', 'odom_t')):
        run[key] = run[key].copy()
        run[key][run[t] > t_k] += 100.0
    new = make_windows(run, CFG)
    for key in ('u_hist', 'v', 'imu_hist', 'phys'):
        assert np.array_equal(ref[key][n], new[key][n]), key
    assert not np.allclose(ref['target'][n], new['target'][n])


def test_context_is_the_newest_data_oldest_first():
    run = make_run()
    w = make_windows(run, CFG)
    n = 700
    t_k = w['t'][n] + 1e-9
    i = np.flatnonzero(run['imu_t'] <= t_k)[-CFG.history:]
    k = np.flatnonzero(run['cmd_t'] <= t_k)[-CFG.cmd_history:]
    assert np.array_equal(w['imu_hist'][n], np.c_[run['gyro'], run['acc']][i])
    assert np.array_equal(w['u_hist'][n], run['u'][k])


def test_targets_and_residual():
    run = make_run()
    w = make_windows(run, CFG)
    tq = w['t'][:, None] - T0 + CFG.dt * np.arange(1, CFG.horizon + 1)
    gyro, acc = imu_truth(tq.ravel())
    truth = np.concatenate([gyro, acc], 1).reshape(w['target'].shape)
    assert np.allclose(w['target'], truth, atol=1e-4)
    # rollout: starts at the IMU A yaw rate, first-order towards u_k
    n = 300
    w0, u = w['imu_hist'][n, -1, 2], w['u_hist'][n, -1]
    expect = u[1] + (w0 - u[1]) * np.exp(-CFG.dt * np.arange(1, CFG.horizon + 1) / CFG.tau_omega)
    assert np.allclose(w['phys'][n, :, 2], expect)
    assert np.allclose(w['phys'][:, :, 5], GRAVITY)


def test_cmd_const_flag():
    run = make_run()
    w = make_windows(run, CFG)
    for n in range(0, len(w['t']), 37):
        sel = (run['cmd_t'] >= w['t'][n]) & (run['cmd_t'] <= w['t'][n] + CFG.horizon * CFG.dt)
        assert w['cmd_const'][n] == bool(np.all(run['u'][sel] == run['u'][sel][0]))


def test_gap_duplicate_and_stale_windows():
    clean = make_windows(make_run(), CFG)
    run = make_run()
    keep = (run['imu_t'] < T0 + 20.0) | (run['imu_t'] > T0 + 20.1)
    for key in ('imu_t', 'imu_t_rec', 'gyro', 'acc'):
        run[key] = run[key][keep]
    w = make_windows(run, CFG)
    assert w['dropped']['IMU gap'] > 0
    span = CFG.history * 0.01
    near = (w['t'] > T0 + 20.1 - 0.2) & (w['t'] < T0 + 20.0 + span)
    assert not near.any()
    assert len(w['t']) + w['dropped']['IMU gap'] == len(clean['t'])

    run = make_run()
    keep = (run['odom_t'] < T0 + 20.0) | (run['odom_t'] > T0 + 21.0)
    run['odom_t'], run['odom_v'] = run['odom_t'][keep], run['odom_v'][keep]
    w = make_windows(run, CFG)
    assert w['dropped']['old odometry'] > 0
    assert not ((w['t'] > T0 + 20.1) & (w['t'] < T0 + 21.0)).any()

    run = make_run()
    run['imu_t'] = run['imu_t'].copy()
    run['imu_t'][2000] = run['imu_t'][1999]          # two reports with the same stamp
    assert np.isfinite(make_windows(run, CFG)['target']).all()


def test_lowpass_only_touches_the_accelerometer_targets():
    run = make_run()
    run['acc'] = run['acc'] + 0.5 * np.sin(2 * np.pi * 40 * run['imu_t'])[:, None]
    w = make_windows(run, WindowConfig(**{**CFG.to_dict(), 'acc_lowpass': 15.0}))
    assert np.array_equal(w['target'][..., :3], w['target_raw'][..., :3])
    assert (w['target_raw'][..., 5] - GRAVITY).std() > 0.3
    assert (w['target'][..., 5] - GRAVITY).std() < 0.05
    assert np.array_equal(w['imu_hist'][5], np.c_[run['gyro'], run['acc']][
        np.flatnonzero(run['imu_t'] <= w['t'][5] + 1e-9)[-CFG.history:]])


def test_mounting_is_recovered():
    R = rotation(np.array([0.05, 0.98, 0.16]), np.array([-1.0, 0.1, 0.0]))
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) > 0
    runs = [make_run(120.0, rest=6.0, R_BA=R, name=f'run_s{i}') for i in (1, 2)]
    lag, kobuki = 0.04, []
    for r in runs:                                    # Kobuki signals are late
        t = r['odom_t']
        r['odom_v'] = np.interp(t - lag, t, r['odom_v'])
        kobuki.append((t, np.interp(t - lag, r['imu_t'], r['gyro'] @ R[2])))
    est, checks = estimate(runs, kobuki)
    assert np.degrees(np.arccos((np.trace(est @ R.T) - 1) / 2)) < 1.0
    assert abs(checks['runs'][0]['kobuki_lag_s'] - lag) < 0.011
    assert not warnings(checks)


def test_split_rejects_shared_runs(tmp_path):
    for n in ('floor_s1_x', 'floor_s2_x', 'floor_s3_x'):
        (tmp_path / n).mkdir()
        (tmp_path / n / 'metadata.yaml').write_text('')
    s = split_runs(tmp_path, ['s1'], ['s2'], ['s3'])
    assert [d.name for d in s['test']] == ['floor_s3_x']
    with pytest.raises(ValueError):
        split_runs(tmp_path, ['s1', 's2'], ['s2'], ['s3'])
    with pytest.raises(ValueError):
        split_runs(tmp_path, ['s1'], ['s2'], ['s4'])


@pytest.mark.parametrize('kind', ['unet', 'dit'])
def test_fit_reduces_the_loss(kind, monkeypatch):
    monkeypatch.setattr(dsm, 'load_run', lambda d, R: make_run(20.0))
    data = ResidualDataset(['a'], None, CFG)
    assert data.context.shape[1] == CFG.context_dim == 211
    assert torch.allclose(data.phys + data.residual, data.target, atol=1e-4)
    torch.manual_seed(0)
    small = (dict(base_channels=16, channel_mults=(1, 2), blocks_per_level=1) if kind == 'unet'
             else dict(hidden=32, depth=2, heads=2))
    model = build_model(kind, CFG.horizon, CFG.context_dim, small)
    model.set_normalization(data.context, data.residual)
    args = argparse.Namespace(seed=0, batch_size=64, lr=2e-3, weight_decay=0.0, epochs=12, warmup=5,
                              grad_clip=1.0, ema=0.99, patience=100)
    best = []
    rows = fit(model, data, data, args, torch.device('cpu'), lambda m, e, v: best.append(v), log=lambda s: None)
    assert rows[-1]['val_loss'] < 0.7 * rows[0]['val_loss']
    assert best[-1] == min(r['val_loss'] for r in rows)


def test_crps_and_coverage():
    torch.manual_seed(0)
    y, x = torch.randn(4000, 1, 6), torch.randn(4000, 32, 1, 6)
    assert torch.allclose(crps(x, y), torch.full((1, 6), 1 / np.pi ** 0.5), atol=0.03)  # N(0,1): 1/sqrt(pi)
    assert torch.allclose(coverage(x, y, 0.9), torch.full((1, 6), ideal_coverage(0.9, 32)), atol=0.03)
