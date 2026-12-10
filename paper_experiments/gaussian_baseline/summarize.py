#!/usr/bin/env python3
"""Per-origin results of eval_conditioning.py -> RMSE / CRPS / coverage per subset and paired block-bootstrap intervals.

    python3 paper_experiments/gaussian_baseline/summarize.py        # -> runs/gaussian_baseline/summary.json

Subsets (find_examples.py, from the M = 16 flow candidates): time since the last command step, and "bimodal"
(2-means of the yaw candidates, separation >= 2, smaller cluster >= 20 %). Intervals: paired bootstrap over
1 s blocks of origins (neighbouring origins overlap), 1000 resamples, 95 % percentile intervals of the RMSE
difference in mrad/s.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'runs' / 'gaussian_baseline'
RUNS = ['gimbal_floor_s5', 'chopsticks_random_s5']
PERIODS = ['50ms', '100ms']
SINCE_BINS = [(0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, np.inf)]
MIN_SEP, MIN_FRAC = 2.0, 0.2
BLOCK_S, N_BOOT, SEED = 1.0, 1000, 0
YAW = 2
# differences (a - b) with intervals
PAIRS = [('gaussA', 'flow256 eq8'), ('gaussA', 'flow16 eq8'), ('gaussB', 'flow16 eq8'), ('gaussB', 'flow256 eq8'),
         ('gaussB', 'mse'), ('flow16 eq8', 'mse'), ('flow256 eq8', 'flow256 mean'), ('flow16 eq8', 'flow16 mean'),
         ('gaussA', 'flow256 mean')]


def subsets(info):
    since = info['since_step']
    out = {'all': np.ones(len(since), bool)}
    for lo, hi in SINCE_BINS:
        out[f'since {lo}-{hi}'] = (since >= lo) & (since < hi)
    out['since 0-0.2'] = since < 0.2
    bi = (info['score'] >= MIN_SEP) & (info['frac_min'] >= MIN_FRAC)
    out['bimodal'], out['not bimodal'] = bi, ~bi
    return out


def main():
    gauss_ck = {}
    for r in (4, 8):
        p = ROOT / 'runs' / f'gauss_r{r}_all' / 'best.pt'
        if p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=True)
            gauss_ck[f'gaussB_r{r}'] = {'val_nll': float(ck['val_loss']), 'epoch': int(ck['epoch'])}
    primary = min(gauss_ck, key=lambda k: gauss_ck[k]['val_nll'])
    print(f'variant B: {gauss_ck}, primary (lowest validation NLL): {primary}')
    rng = np.random.default_rng(SEED)
    summary = {'gaussB_primary': primary, 'gaussB_checkpoints': gauss_ck, 'runs': {}}
    for run in RUNS:
        z = np.load(OUT / f'perorigin_{run}_s1.npz')
        info = {k[5:]: z[k] for k in z.files if k.startswith('info/')}
        methods = sorted({k.split('/')[0] for k in z.files if '/' in k and not k.startswith('info/')})
        alias = {m: m for m in methods}
        alias['gaussB'] = primary
        t = info['t']
        block = np.floor((t - t[0]) / BLOCK_S).astype(int)
        _, block = np.unique(block, return_inverse=True)
        nb = block.max() + 1
        boot = rng.integers(0, nb, size=(N_BOOT, nb))
        res = {'origins': int(len(t)), 'blocks': int(nb), 'params': json.loads(str(z['params'])), 'subsets': {}}
        for sname, mask in subsets(info).items():
            entry = {'n': int(mask.sum()), 'share': float(mask.mean()), 'methods': {}, 'diffs': {}}
            cnt = np.bincount(block[mask], minlength=nb).astype(float)
            cnt_boot = cnt[boot].sum(1)
            for m in methods + ['gaussB']:
                mm = alias[m]
                e = {}
                for i, P in enumerate(PERIODS):
                    sq = z[f'{mm}/sq'][mask, i].astype(np.float64)
                    rmse = np.sqrt(sq.mean(0)) * 1e3
                    d = {'rmse_yaw': float(rmse[YAW]), 'rmse_axes': rmse.tolist(), 'rmse_3axis_mean': float(rmse.mean()),
                         'crps_yaw': float(z[f'{mm}/crps'][mask, i, YAW].mean() * 1e3),
                         'crps_3axis_mean': float(z[f'{mm}/crps'][mask, i].mean() * 1e3),
                         'cover90_yaw': float(np.mean(z[f'{mm}/cover'][mask, i, YAW])),
                         'sd_yaw': float(z[f'{mm}/sd'][mask, i, YAW].mean() * 1e3)}
                    s_blk = np.bincount(block[mask], weights=sq[:, YAW], minlength=nb)
                    d['rmse_yaw_ci'] = np.percentile(np.sqrt(s_blk[boot].sum(1) / cnt_boot) * 1e3, [2.5, 97.5]).tolist()
                    if f'{mm}/ess' in z.files:
                        d['ess'] = float(z[f'{mm}/ess'][mask, i, YAW].mean())
                    e[P] = d
                entry['methods'][m] = e
            for a, b in PAIRS:
                entry['diffs'][f'{a} - {b}'] = {}
                for i, P in enumerate(PERIODS):
                    out = {}
                    for ax_name, ax in (('yaw', [YAW]), ('3axis_mean', [0, 1, 2])):
                        sa = np.stack([np.bincount(block[mask], weights=z[f'{alias[a]}/sq'][mask, i, k].astype(np.float64),
                                                   minlength=nb) for k in ax])
                        sb = np.stack([np.bincount(block[mask], weights=z[f'{alias[b]}/sq'][mask, i, k].astype(np.float64),
                                                   minlength=nb) for k in ax])
                        point = (np.sqrt(sa.sum(1) / cnt.sum()) - np.sqrt(sb.sum(1) / cnt.sum())).mean() * 1e3
                        ra = np.sqrt(sa[:, boot].sum(-1) / cnt_boot)          # (axes, N_BOOT)
                        rb = np.sqrt(sb[:, boot].sum(-1) / cnt_boot)
                        diff = (ra - rb).mean(0) * 1e3
                        lo, hi = np.percentile(diff, [2.5, 97.5])
                        out[ax_name] = [float(point), float(lo), float(hi)]
                    entry['diffs'][f'{a} - {b}'][P] = out
            res['subsets'][sname] = entry
        summary['runs'][run] = res
        a = res['subsets']['all']['methods']
        print(f"{run}: {res['origins']} origins, {nb} blocks; yaw RMSE 50 ms: " +
              ', '.join(f"{m} {a[m]['50ms']['rmse_yaw']:.1f}" for m in a))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(OUT / 'summary.json')


if __name__ == '__main__':
    sys.exit(main())
