#!/usr/bin/env python3
"""Offline replay of the proposal weighting (eqs. 8, 9) against a deterministic predictor.

    python3 tools/flow_predictor/replay_weighting.py --flow runs/unet/best.pt \\
        --det runs/unet_mse/best.pt --data data/no_paper --tune
    python3 tools/flow_predictor/replay_weighting.py --flow runs/unet/best.pt \\
        --det runs/unet_mse/best.pt --data data/no_paper --split test --p0 ... --p1 ...

The predictor runs every `period` and the controller every dt. At the controller
tick t = t_k + n dt (n = 0 .. period/dt - 1) the newest prediction is n steps old,
and the IMU A gyro has been measured at steps 1..n. The controller needs the
prediction at t + T_a = step n + a. Errors are averaged over n, i.e. over the
ticks of one predictor period. Methods:

  physical      rollout of the physical model from t_k (held)
  det           deterministic network from t_k (held)
  flow mean     plain mean of the M proposals from t_k (held)
  flow eq.8     weighted mean, weights updated with the gyro at steps 1..n
  det fresh     deterministic network from the newest /base_command window at t:
                a bound for running inference at every tick (no inference time)
  persistence   newest gyro sample held
  anchored      newest gyro sample + change of the eq. 8 weighted mean from the
                time of that sample to t + T_a (Paper_changes.md §11); at n = 0
                the change starts at step 1, the first predicted step

The gyro "measurement" at step j is the IMU A gyro interpolated at t_k + j dt, the
same signal as the gyro targets. Sigma_gyr is the per-axis gyro variance in the
first rest of the evaluated run's sequence. --tune picks p0, p1 on the
evaluated split (use it on val only), minimizing the mean squared angular-velocity
error over all periods and leads given.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import CHANNELS, checkpoint_mounting, find_runs, load_run, make_windows, mounting_for, pack_context
from evaluate import load_checkpoint, sample_trajectories

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src' / 'gimbal_control'))
from gimbal_control.proposal_weighting import effective_sample_size, log_weight_history  # noqa: E402

P0_GRID = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
P1_GRID = [0.0, 1e-5, 1e-4, 1e-3]


class Windows:
    """Arrays of one run's windows, plus the tensors the networks need."""

    def __init__(self, run, cfg):
        w = make_windows(run, cfg)
        self.t, self.phys, self.truth = w['t'], w['phys'], w['target']
        self.last_imu, self.cmd_const = w['imu_hist'][:, -1], w['cmd_const']
        u_v = np.concatenate([w['u_hist'].reshape(len(self.t), -1), w['v'][:, None]], axis=1)
        self.context = pack_context(torch.as_tensor(u_v).float(), torch.as_tensor(w['imu_hist']).float())


class SampleSet:
    """Adapter for evaluate.sample_trajectories (needs .context and .phys)."""

    def __init__(self, win):
        self.context, self.phys = win.context, torch.as_tensor(win.phys).float()


def rest_gyro_variance(run, margin=0.5):
    """Per-axis gyro variance in the first segment of the sequence, a rest (make_sequence.py).

    Not the time before the sequence: there the gyro output can be constant.
    """
    t0 = run['seg_t'][run['seg'] == 0]
    t1 = run['seg_t'][run['seg'] == 1]
    if not len(t0) or not len(t1):
        raise SystemExit(f'{run["name"]}: no first segment in excitation_segment')
    rest = (run['imu_t_rec'] > t0[0] + margin) & (run['imu_t_rec'] < t1[0] - margin)
    var = run['gyro'][rest].var(axis=0)
    if rest.sum() < 50 or np.any(var <= 0):
        raise SystemExit(f'{run["name"]}: no usable gyro rest in the first segment')
    return var


@torch.no_grad()
def deterministic(model, context, batch=2048):
    return torch.cat([model.predict(c) for c in context.split(batch)]).numpy()


def fresh_prediction(win, det_all, origins, n, a, dt):
    """Deterministic prediction for t_k + (n + a) dt from the newest window at t_k + n dt."""
    t = win.t[origins] + n * dt
    k = np.searchsorted(win.t, t + 1e-6, side='right') - 1
    s = (t + a * dt - win.t[k]) / dt                              # steps after that window, >= a >= 1
    i0 = np.clip(np.floor(s).astype(int), 1, det_all.shape[1] - 1)
    frac = (s - i0)[:, None]
    pred = det_all[k] + win.phys[k]
    return (1 - frac) * pred[np.arange(len(k)), i0 - 1] + frac * pred[np.arange(len(k)), i0]


def collect(runs, flow, det, cfg, a_args):
    """Per run: windows, origins, flow proposals (B, M, F, 3), deterministic predictions."""
    out = []
    for run in runs:
        win = Windows(run, cfg)
        origins = np.arange(0, len(win.t), a_args.stride)
        det_all = deterministic(det, win.context)
        props = sample_trajectories(flow, SampleSet(win), torch.as_tensor(origins), a_args.num_samples,
                                    a_args.num_steps, torch.device('cpu')).numpy()
        out.append({'name': run['name'], 'win': win, 'origins': origins, 'det_all': det_all,
                    'props': props, 'sigma2': rest_gyro_variance(run)})
        print(f'{run["name"]}: {len(origins)} origins, gyro noise at rest '
              f'{np.sqrt(out[-1]["sigma2"]).round(5).tolist()} rad/s', flush=True)
    return out


def errors(data, periods, leads, p0, p1, dt):
    """Squared errors per method, period, lead: dict[(P, a)][method] -> (n_samples, 3), plus mask info."""
    res = {}
    for d in data:
        win, o, props = d['win'], d['origins'], d['props']
        n_max = max(periods)
        hist = log_weight_history(props, win.truth[o, :n_max - 1], d['sigma2'], p0, p1)
        for P, a in itertools.product(periods, leads):
            for n in range(P):
                i = n + a                                         # step index 1..F
                if i > props.shape[2]:
                    raise SystemExit(f'period {P} and lead {a} need step {i} > F = {props.shape[2]}')
                truth = win.truth[o, i - 1]
                weighted = np.einsum('bm,bmd->bd', np.exp(hist[:, n]), props[:, :, i - 1])
                persist = win.last_imu[o] if n == 0 else win.truth[o, n - 1]
                weighted_now = np.einsum('bm,bmd->bd', np.exp(hist[:, n]), props[:, :, max(n, 1) - 1])
                preds = {'physical': win.phys[o, i - 1], 'det': win.phys[o, i - 1] + d['det_all'][o, i - 1],
                         'flow mean': props[:, :, i - 1].mean(1), 'flow eq.8': weighted,
                         'det fresh': fresh_prediction(win, d['det_all'], o, n, a, dt), 'persistence': persist,
                         'anchored': persist + weighted - weighted_now}
                slot = res.setdefault((P, a), {'const': [], 'ess': []})
                for name, p in preds.items():
                    slot.setdefault(name, []).append((p - truth) ** 2)
                slot['const'].append(win.cmd_const[o])
                slot['ess'].append(effective_sample_size(hist[:, n]))
    return {key: {m: np.concatenate(v) for m, v in slot.items()} for key, slot in res.items()}


def omega_mse(res, method):
    return float(np.mean([v[method].sum(1).mean() for v in res.values()]))


def tune(data, periods, leads, dt):
    best = None
    for p0, p1 in itertools.product(P0_GRID, P1_GRID):
        if p0 == 0 and p1 == 0:
            continue
        mse = omega_mse(errors(data, periods, leads, p0, p1, dt), 'flow eq.8')
        print(f'  p0 {p0:7.0e}  p1 {p1:7.0e}  omega MSE {mse:.6f}', flush=True)
        if best is None or mse < best[0]:
            best = (mse, p0, p1)
    return best[1], best[2]


METHODS = ['physical', 'persistence', 'det', 'flow mean', 'flow eq.8', 'anchored', 'det fresh']


def table(res, dt, channels=(2, 0, 1)):
    lines = []
    for group, sel in (('all', None), ('command changes in the horizon', False)):
        lines.append(f'\n{group}: RMSE at t + T_a, averaged over the controller ticks of one predictor period')
        lines.append(f'{"period":>7s} {"T_a":>5s} {"method":12s}' + ''.join(f'{CHANNELS[c]:>9s}' for c in channels)
                     + '   mean ESS')
        for (P, a), v in sorted(res.items()):
            mask = np.ones(len(v['const']), bool) if sel is None else v['const'] == sel
            for m in METHODS:
                r = np.sqrt(v[m][mask].mean(0))
                ess = f'{v["ess"][mask].mean():8.1f}' if m == 'flow eq.8' else ''
                lines.append(f'{P * dt * 1e3:5.0f}ms {a * dt * 1e3:3.0f}ms {m:12s}'
                             + ''.join(f'{r[c]:9.4f}' for c in channels) + f'   {ess}')
            lines.append('')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--flow', required=True, help='flow-matching checkpoint')
    p.add_argument('--det', required=True, help='deterministic checkpoint (--objective mse)')
    p.add_argument('--data', required=True, nargs='+', help='one or more directories with run directories')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--runs', nargs='+', help="use these runs instead of the flow checkpoint's split; the two "
                   'checkpoints may then come from different splits')
    p.add_argument('--period-ms', type=float, nargs='+', default=[50, 100], help='predictor period(s)')
    p.add_argument('--lead-ms', type=float, nargs='+', default=[20, 50, 100], help='T_a value(s)')
    p.add_argument('--mounting', help="IMU A mounting file (one R_BA or groups) instead of the flow checkpoint's")
    p.add_argument('--p0', type=float, help='(rad/s)^2')
    p.add_argument('--p1', type=float, help='(rad/s)^2 per step')
    p.add_argument('--tune', action='store_true', help='grid search p0, p1 on this split (val only)')
    p.add_argument('-M', '--num-samples', type=int, default=32)
    p.add_argument('-N', '--num-steps', type=int, default=10)
    p.add_argument('--stride', type=int, default=10)
    p.add_argument('--out', help='JSON file (default next to the flow checkpoint)')
    a = p.parse_args(argv)
    if a.tune == (a.p0 is not None):
        raise SystemExit('give either --tune or --p0/--p1')
    if a.tune and a.split == 'test':
        raise SystemExit('tune on val, then evaluate the test run with --p0/--p1')

    flow, cfg, ck = load_checkpoint(a.flow, torch.device('cpu'))
    det, cfg_d, ck_d = load_checkpoint(a.det, torch.device('cpu'))
    if ck.get('objective', 'flow') != 'flow' or ck_d.get('objective') != 'mse':
        raise SystemExit('--flow needs a flow-matching and --det a deterministic checkpoint')
    if cfg != cfg_d:
        raise SystemExit('the two checkpoints use different windows')
    if ck.get('mounting', ck['R_BA']) != ck_d.get('mounting', ck_d['R_BA']) and not a.mounting:
        raise SystemExit('the two checkpoints use different IMU A mountings: give --mounting for both')
    if ck['splits'] != ck_d['splits'] and not a.runs:
        raise SystemExit('the two checkpoints use different splits: compare them on the same runs with --runs')
    dt = cfg.dt
    periods = [round(x / 1e3 / dt) for x in a.period_ms]
    leads = [round(x / 1e3 / dt) for x in a.lead_ms]

    dirs = find_runs(a.data, a.runs or ck['splits'][a.split])
    for c, which in ((ck, '--flow'), (ck_d, '--det')):
        if a.runs and any(d.name in c['splits']['train'] for d in dirs):
            print(f'WARNING: a run of --runs is in the training split of {which}')
    mounting = checkpoint_mounting(ck, a.mounting)
    runs = [load_run(d, mounting_for(mounting, d.name)) for d in dirs]
    data = collect(runs, flow, det, cfg, a)
    if a.tune:
        print('tuning p0, p1 (flow eq.8, angular-velocity MSE)')
        p0, p1 = tune(data, periods, leads, dt)
    else:
        p0, p1 = a.p0, a.p1
    res = errors(data, periods, leads, p0, p1, dt)
    print(f'\n{ck["model"]} flow vs {ck_d["model"]} deterministic, split {a.split}, M {a.num_samples}, '
          f'N {a.num_steps}, p0 {p0:g}, p1 {p1:g} (rad/s)^2, RMSE in rad/s')
    print(table(res, dt))

    out = Path(a.out) if a.out else Path(a.flow).parent / f'replay_weighting_{a.split}.json'
    summary = {f'{P * dt * 1e3:.0f}ms/{l * dt * 1e3:.0f}ms': {
        m: np.sqrt(v[m].mean(0)).tolist() for m in METHODS} for (P, l), v in res.items()}
    with open(out, 'w') as f:
        json.dump({'split': a.split, 'p0': p0, 'p1': p1, 'M': a.num_samples, 'N': a.num_steps,
                   'stride': a.stride, 'channels': CHANNELS, 'rmse': summary}, f, indent=1)
    print(out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
