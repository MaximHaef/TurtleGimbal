#!/usr/bin/env python3
"""LSTM (Lu et al.) and U-Net S (flow, M = 8, 16, 32) on every test origin, in the harness of ../gaussian_baseline.

    python3 paper_experiments/model_comparison/eval_stride1.py tune        # s4, stride 2: p0, p1 of eq. 8 for U-Net S
    python3 paper_experiments/model_comparison/eval_stride1.py eval        # s5, stride 1: per-origin errors
    python3 paper_experiments/model_comparison/eval_stride1.py summary     # RMSE per subset + paired block bootstrap

The stride-10 replays of ../model_comparison scored only every 10th origin. This script puts the two models that
are not in ../gaussian_baseline (stride 1) on the same footing: same origins, replay timing (T_a = 50 ms, periods
50 / 100 ms), eq. 8 noise model, tuning grid and objective (s4, stride 2, per terrain and per M), subsets (from the
U-Net M candidates, ../gaussian_baseline/eval_conditioning.py eval) and bootstrap (1 s blocks, 1000 resamples, seed 0).
U-Net S candidates: M = 32 per origin, N = 4, one noise draw per batch of origins (seeded as in eval_conditioning.py);
M = 8 and 16 are the first 8 and 16 of them. The MSE U-Net row is recomputed and must equal the stride-1 results
of ../gaussian_baseline exactly (harness check).

Outputs in runs/model_comparison_s1/ (gitignored): tune_<run>.json, perorigin_<run>.npz, summary.json.
gather.sh copies tune_*.json and summary.json to raw/stride1/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'paper_experiments' / 'gaussian_baseline'))
import eval_conditioning as ec  # noqa: E402
from summarize import subsets  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from replay_weighting import deterministic  # noqa: E402

OUT = ROOT / 'runs' / 'model_comparison_s1'
GB = ROOT / 'runs' / 'gaussian_baseline'           # stride-1 results of U-Net M, MSE U-Net, physical, subsets
MS, M_MAX, N_STEPS, SEED = (8, 16, 32), 32, 4, 0
PERIODS = ['50ms', '100ms']
BLOCK_S, N_BOOT, BOOT_SEED, YAW = 1.0, 1000, 0, 2
A, TICKS = ec.A, ec.TICKS
# differences (a - b) with intervals; names without a prefix are from ../gaussian_baseline
PAIRS = [('lstm', 'mse'), ('lstm', 'flow16 eq8'), ('unet_s flow16 eq8', 'flow16 eq8'), ('unet_s flow16 eq8', 'mse'),
         ('unet_s flow16 eq8', 'lstm'), ('unet_s flow16 eq8', 'unet_s flow16 mean'),
         ('unet_s flow32 eq8', 'flow16 eq8'), ('unet_s flow8 eq8', 'flow16 eq8')]


class Ctx:
    def __init__(self, a):
        torch.set_num_threads(a.threads)
        self.a = a
        self.flow, self.cfg, ck = load_checkpoint(a.flow, torch.device('cpu'))
        self.det, cfg_d, ck_d = load_checkpoint(a.det, torch.device('cpu'))
        self.lstm, cfg_l, ck_l = load_checkpoint(a.lstm, torch.device('cpu'))
        assert ck.get('objective', 'flow') == 'flow' and ck_d['objective'] == 'mse' and ck_l['objective'] == 'mse'
        assert self.cfg == cfg_d == cfg_l, 'models with different windows'
        self.mounting = ec.checkpoint_mounting(ck, a.mounting)

    def load(self, run_name, stride):
        d_dir = ec.find_runs(self.a.data, [run_name])[0]
        run = ec.load_run(d_dir, ec.mounting_for(self.mounting, d_dir.name))
        d = ec.Data(run, self.cfg)
        return d, np.arange(0, len(d.t), stride), ec.rest_gyro_variance(run)

    def sample(self, d, origins):
        """U-Net S candidates (n, M_MAX, F, 3) in rad/s = physical rollout + residuals."""
        F, out, t0 = self.cfg.horizon, [], time.time()
        for b0 in range(0, len(origins), self.a.batch):
            o = origins[b0:b0 + self.a.batch]
            gen = torch.Generator().manual_seed(SEED * 1_000_003 + b0)
            noise = torch.randn((len(o), M_MAX, F, 3), generator=gen)
            with torch.no_grad():
                res = self.flow.sample(d.context[o], M_MAX, N_STEPS, noise=noise).numpy()
            out.append((d.phys[o][:, None] + res).astype(np.float32))
            if (b0 // self.a.batch) % 50 == 0:
                print(f'  sampled {b0 + len(o)}/{len(origins)}, {time.time() - t0:.0f} s', flush=True)
        return np.concatenate(out)


def tune_stage(c):
    OUT.mkdir(parents=True, exist_ok=True)
    for run_name in ec.VAL:
        d, origins, sigma2 = c.load(run_name, c.a.stride)
        x_all = c.sample(d, origins)
        sums, n_tot = {}, 0

        def add(key, sq):
            sums[key] = sums.get(key, 0) + ec.objective(sq).sum(0)

        for sl in ec.chunks(len(origins), c.a.chunk):
            o, x = origins[sl], np.asarray(x_all[sl], dtype=np.float64)
            truth = d.truth[o]
            y, q = truth[:, A - 1:A - 1 + TICKS], slice(A - 1, A - 1 + TICKS)
            for M in MS:
                add(f'unet_s flow{M} mean', (x[:, :M, q].mean(1) - y) ** 2)
                for p0, p1 in ec.GRID:
                    add(f'unet_s flow{M} eq8|{p0}|{p1}', ec.eq8_ticks(x[:, :M], truth, sigma2, p0, p1, full=False)['sq'])
            n_tot += len(o)
        obj = {k: float(v.mean() / n_tot) for k, v in sums.items()}
        best = {}
        for k, v in obj.items():
            method, *par = k.split('|')
            if par and (method not in best or v < best[method]['objective']):
                best[method] = {'objective': v, 'p0': float(par[0]), 'p1': float(par[1])}
            elif not par:
                best[method] = {'objective': v}
        path = OUT / f'tune_{run_name}.json'
        path.write_text(json.dumps({'run': run_name, 'stride': c.a.stride, 'origins': len(origins),
                                    'flow': str(Path(c.a.flow).resolve()), 'objective': obj, 'best': best}, indent=1))
        print(run_name, json.dumps({k: v for k, v in best.items() if 'eq8' in k}), flush=True)


def eval_stage(c):
    OUT.mkdir(parents=True, exist_ok=True)
    for run_name in ec.TEST:
        tune = json.loads((OUT / f'tune_{ec.VAL_OF[run_name]}.json').read_text())['best']
        params = {M: tune[f'unet_s flow{M} eq8'] for M in MS}
        print(run_name, {M: (p['p0'], p['p1']) for M, p in params.items()}, flush=True)
        d, origins, sigma2 = c.load(run_name, c.a.stride)
        x_all = c.sample(d, origins)
        det_all, lstm_all = deterministic(c.det, d.context), deterministic(c.lstm, d.context)
        res = {}
        for sl in ec.chunks(len(origins), c.a.chunk):
            o, x = origins[sl], np.asarray(x_all[sl], dtype=np.float64)
            truth = d.truth[o]
            y, q = truth[:, A - 1:A - 1 + TICKS], slice(A - 1, A - 1 + TICKS)
            per = {'mse': ec.ticks_point(d.phys[o, q] + det_all[o, q], y),
                   'lstm': ec.ticks_point(d.phys[o, q] + lstm_all[o, q], y)}
            for M in MS:
                uni = [ec.metrics_samples(x[:, :M, A - 1 + n], np.full((len(o), M), 1.0 / M), y[:, n])
                       for n in range(TICKS)]
                per[f'unet_s flow{M} mean'] = {k: np.stack([u[k] for u in uni], 1) for k in uni[0]}
                per[f'unet_s flow{M} eq8'] = ec.eq8_ticks(x[:, :M], truth, sigma2, params[M]['p0'], params[M]['p1'])
            for m, v in per.items():
                for k, arr in ec.Acc.periods(v).items():
                    res.setdefault(f'{m}/{k}', []).append(arr.astype(np.float32))
            print(f'{run_name}: {sl.stop}/{len(origins)} origins', flush=True)
        out = {k: np.concatenate(v) for k, v in res.items()}
        ref = np.load(GB / f'perorigin_{run_name}_s1.npz')
        assert np.array_equal(ref['origins'], origins), 'origins differ from ../gaussian_baseline'
        assert np.allclose(ref['mse/sq'], out['mse/sq'], rtol=1e-5, atol=1e-12), 'MSE row differs from ../gaussian_baseline'
        print(f'{run_name}: MSE row equals ../gaussian_baseline', flush=True)
        np.savez_compressed(OUT / f'perorigin_{run_name}.npz', origins=origins, stride=c.a.stride,
                            params=json.dumps({str(M): p for M, p in params.items()}), **out)


def summary_stage(c):
    rng = np.random.default_rng(BOOT_SEED)
    summary = {'runs': {}}
    for run_name in ec.TEST:
        ref = np.load(GB / f'perorigin_{run_name}_s1.npz')
        new = np.load(OUT / f'perorigin_{run_name}.npz')
        assert np.array_equal(ref['origins'], new['origins'])
        sq = {k[:-3]: ref[k] for k in ref.files if k.endswith('/sq')}
        sq.update({k[:-3]: new[k] for k in new.files if k.endswith('/sq') and not k.startswith('mse/')})
        crps = {k[:-5]: z[k] for z in (ref, new) for k in z.files if k.endswith('/crps')}
        info = {k[5:]: ref[k] for k in ref.files if k.startswith('info/')}
        t = info['t']
        _, block = np.unique(np.floor((t - t[0]) / BLOCK_S).astype(int), return_inverse=True)
        nb = block.max() + 1
        boot = rng.integers(0, nb, size=(N_BOOT, nb))
        methods = ['physical', 'mse', 'flow16 eq8', 'lstm'] + [f'unet_s flow{M} {w}' for M in MS for w in ('mean', 'eq8')]
        res = {'origins': int(len(t)), 'blocks': int(nb), 'params': json.loads(str(new['params'])), 'subsets': {}}
        for sname, mask in subsets(info).items():
            cnt = np.bincount(block[mask], minlength=nb).astype(float)
            cnt_boot = cnt[boot].sum(1)
            blk = {m: [np.bincount(block[mask], weights=sq[m][mask, i, YAW].astype(np.float64), minlength=nb)
                       for i in range(len(PERIODS))] for m in methods}
            entry = {'n': int(mask.sum()), 'methods': {}, 'diffs': {}}
            for m in methods:
                entry['methods'][m] = {P: {
                    'rmse_yaw': float(np.sqrt(blk[m][i].sum() / cnt.sum()) * 1e3),
                    'rmse_yaw_ci': np.percentile(np.sqrt(blk[m][i][boot].sum(1) / cnt_boot) * 1e3, [2.5, 97.5]).tolist(),
                    'crps_yaw': float(crps[m][mask, i, YAW].mean() * 1e3)} for i, P in enumerate(PERIODS)}
            for a_, b_ in PAIRS:
                entry['diffs'][f'{a_} - {b_}'] = {}
                for i, P in enumerate(PERIODS):
                    point = (np.sqrt(blk[a_][i].sum() / cnt.sum()) - np.sqrt(blk[b_][i].sum() / cnt.sum())) * 1e3
                    diff = (np.sqrt(blk[a_][i][boot].sum(1) / cnt_boot) - np.sqrt(blk[b_][i][boot].sum(1) / cnt_boot)) * 1e3
                    entry['diffs'][f'{a_} - {b_}'][P] = [float(point), *np.percentile(diff, [2.5, 97.5]).tolist()]
            res['subsets'][sname] = entry
        summary['runs'][run_name] = res
        a = res['subsets']['all']
        print(f'\n{run_name} ({res["origins"]} origins, {nb} blocks), yaw RMSE mrad/s, all origins')
        for m in methods:
            print(f'  {m:22s} ' + '  '.join(f'{P} {a["methods"][m][P]["rmse_yaw"]:6.1f}' for P in PERIODS))
        for k, v in a['diffs'].items():
            print(f'  {k:40s} ' + '  '.join(f'{P} {p:+.1f} [{lo:+.1f}, {hi:+.1f}]' for P, (p, lo, hi) in v.items()))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(OUT / 'summary.json')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('stage', choices=['tune', 'eval', 'summary'])
    p.add_argument('--stride', type=int)
    p.add_argument('--flow', default=str(ROOT / 'runs/unet_s_all/best.pt'))
    p.add_argument('--det', default=str(ROOT / 'runs/unet_mse_all/best.pt'))
    p.add_argument('--lstm', default=str(ROOT / 'runs/lstm_all/best.pt'))
    p.add_argument('--data', nargs='+', default=[str(ROOT / 'data/no_paper'), str(ROOT / 'bags')])
    p.add_argument('--mounting', default=str(ROOT / 'tools/flow_predictor/imu_a_mountings.yaml'))
    p.add_argument('--batch', type=int, default=64, help='origins per sampling batch')
    p.add_argument('--chunk', type=int, default=512, help='origins per evaluation chunk')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if a.stride is None:
        a.stride = {'tune': 2, 'eval': 1, 'summary': 1}[a.stage]
    c = Ctx(a) if a.stage != 'summary' else None
    {'tune': tune_stage, 'eval': eval_stage, 'summary': summary_stage}[a.stage](c)


if __name__ == '__main__':
    main()
