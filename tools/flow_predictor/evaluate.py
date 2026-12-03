#!/usr/bin/env python3
"""Evaluate a checkpoint of train.py on its validation or test runs.

    python3 tools/flow_predictor/evaluate.py runs/unet/best.pt --data data/no_paper
    python3 tools/flow_predictor/evaluate.py runs/unet/best.pt --data data/no_paper --split test

Choose between models on the validation runs; use --split test once at the end.
Compares the mean of the M samples with the physical model alone and with
persistence (the newest IMU A sample), and checks the spread of the samples.
For a deterministic (--objective mse) checkpoint all M samples are equal: CRPS is
then the mean absolute error, and the coverage numbers mean nothing.
Writes metrics_<split>.json next to the checkpoint.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import CHANNELS, ResidualDataset, WindowConfig, find_runs
from train import build_model, pick_device

REPORT_MS = [10, 50, 100, 150, 200]


def load_checkpoint(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = WindowConfig(**ck['window'])
    model = build_model(ck['model'], cfg.horizon, cfg.context_dim, ck['net_args'], ck.get('objective', 'flow'))
    model.load_state_dict(ck['state_dict'])
    return model.to(device).eval(), cfg, ck


@torch.no_grad()
def sample_trajectories(model, dataset, index, num_samples, num_steps, device, seed=0, batch=64):
    """Predicted trajectories (n, M, F, 6) = physical rollout + sampled residuals."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for idx in index.split(batch):
        noise = torch.randn((len(idx), num_samples, model.horizon, model.dim), generator=gen).to(device)
        res = model.sample(dataset.context[idx].to(device), num_samples, num_steps, noise=noise).cpu()
        out.append(dataset.phys[idx][:, None] + res)
    return torch.cat(out)


def rmse(pred, target):
    return (pred - target).pow(2).mean(dim=0).sqrt()                     # (F, 6)


def crps(samples, target):
    """Mean fair CRPS (F, 6) of samples (n, M, F, 6): E|X - y| - 0.5 E|X - X'|."""
    m = samples.shape[1]
    abs_err = (samples - target[:, None]).abs().mean(dim=1)
    s = samples.sort(dim=1).values
    w = (2 * torch.arange(1, m + 1, dtype=s.dtype) - m - 1).view(1, m, 1, 1)
    pair = 2 * (w * s).sum(dim=1) / (m * (m - 1))                       # E|X - X'| without i = i'
    return (abs_err - 0.5 * pair).mean(dim=0)


def coverage(samples, target, level):
    """Fraction of targets inside the central `level` interval of the samples, (F, 6)."""
    lo = samples.quantile((1 - level) / 2, dim=1)
    hi = samples.quantile((1 + level) / 2, dim=1)
    return ((target >= lo) & (target <= hi)).float().mean(dim=0)


def ideal_coverage(level, m):
    """Coverage a perfect sampler reaches with M samples (interpolated quantiles)."""
    return level * (m - 1) / (m + 1)


def metrics(samples, dataset, index, mask):
    idx = index[mask]
    smp, target, raw = samples[mask], dataset.target[idx], dataset.target_raw[idx]
    phys, mean = dataset.phys[idx], smp.mean(dim=1)
    persist = dataset.last_imu[idx][:, None].expand_as(target)
    res = {'n': int(len(idx)),
           'rmse': {'network': rmse(mean, target), 'physical': rmse(phys, target),
                    'persistence': rmse(persist, target)},
           'rmse_raw': {'network': rmse(mean, raw), 'physical': rmse(phys, raw),
                        'persistence': rmse(persist, raw)},
           'crps': {'network': crps(smp, target), 'physical': (phys - target).abs().mean(dim=0)},
           'coverage': {f'{int(100 * q)}': coverage(smp, target, q) for q in (0.5, 0.9)}}
    return res


def to_list(x):
    if isinstance(x, dict):
        return {k: to_list(v) for k, v in x.items()}
    return x.tolist() if isinstance(x, torch.Tensor) else x


def print_table(title, res, steps, dt):
    print(f'\n{title}, {res["n"]} windows')
    print(f'{"":24s}' + ''.join(f'{c:>9s}' for c in CHANNELS) + '   (wx..wz rad/s, ax..az m/s^2)')
    for key, label in (('rmse', 'RMSE'), ('rmse_raw', 'RMSE, unfiltered acc')):
        for j in steps:
            for name, v in res[key].items():
                print(f'{label[:8] if key == "rmse" else "raw":8s}{(j + 1) * dt * 1e3:4.0f} ms {name:11s}'
                      + ''.join(f'{x:9.4f}' for x in v[j].tolist()))
    print(f'{"CRPS, horizon mean":24s}' + ''.join(f'{x:9.4f}' for x in res['crps']['network'].mean(0).tolist()))
    for q, v in res['coverage'].items():
        print(f'{"coverage of " + q + " %":24s}' + ''.join(f'{x:9.2f}' for x in v.mean(0).tolist()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('checkpoint')
    p.add_argument('--data', required=True, help='directory with the run directories')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('-M', '--num-samples', type=int, default=32, help='evaluation only (default %(default)s)')
    p.add_argument('-N', '--num-steps', type=int, default=10, help='evaluation only (default %(default)s)')
    p.add_argument('--stride', type=int, default=10,
                   help='use every n-th window; 10 = 0.2 s apart (default %(default)s)')
    p.add_argument('--device', default='auto')
    a = p.parse_args(argv)

    device = pick_device(a.device)
    model, cfg, ck = load_checkpoint(a.checkpoint, device)
    dirs = find_runs(a.data, ck['splits'][a.split])
    ds = ResidualDataset(dirs, np.array(ck['R_BA']), cfg, verbose=True)
    index = torch.arange(0, len(ds), a.stride)
    samples = sample_trajectories(model, ds, index, a.num_samples, a.num_steps, device)

    const = ds.cmd_const[index]
    groups = {'all': torch.ones(len(index), dtype=torch.bool),
              'command constant in the horizon': const, 'command changes in the horizon': ~const}
    results = {k: metrics(samples, ds, index, m) for k, m in groups.items() if m.any()}
    steps = [s for s in (round(ms / 1e3 / cfg.dt) - 1 for ms in REPORT_MS) if 0 <= s < cfg.horizon]
    print(f'{ck["model"]} ({ck.get("objective", "flow")}) epoch {ck["epoch"]}, split {a.split}, M {a.num_samples}, N {a.num_steps}, '
          f'acc low-pass {cfg.acc_lowpass:g} Hz')
    for k, res in results.items():
        print_table(k, res, steps, cfg.dt)
    m = a.num_samples
    print(f'\nideal coverage with M = {m}: 50 % -> {ideal_coverage(0.5, m):.2f}, 90 % -> {ideal_coverage(0.9, m):.2f}')

    out = Path(a.checkpoint).parent / f'metrics_{a.split}.json'
    with open(out, 'w') as f:
        json.dump({'split': a.split, 'M': a.num_samples, 'N': a.num_steps, 'stride': a.stride, 'dt': cfg.dt,
                   'channels': CHANNELS, 'results': to_list(results)}, f)
    print(out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
