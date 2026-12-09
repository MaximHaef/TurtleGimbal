#!/usr/bin/env python3
"""Flow + eq. 8 vs Gaussian predictions with the same live gyro conditioning, in the replay timing of replay_weighting.py.

    python3 paper_experiments/gaussian_baseline/eval_conditioning.py sample --runs gimbal_floor_s4 chopsticks_random_s4 --stride 2
    python3 paper_experiments/gaussian_baseline/eval_conditioning.py sample --runs gimbal_floor_s5 chopsticks_random_s5 --stride 1
    python3 paper_experiments/gaussian_baseline/eval_conditioning.py tune --gauss runs/gauss_r4_all/best.pt runs/gauss_r8_all/best.pt
    python3 paper_experiments/gaussian_baseline/eval_conditioning.py eval --gauss runs/gauss_r4_all/best.pt runs/gauss_r8_all/best.pt
    python3 paper_experiments/gaussian_baseline/eval_conditioning.py check     # stride 10 against ../model_comparison/raw/replay

sample  M = 256 flow candidates (U-Net M, N = 4, seed 0) per origin, written chunk by chunk to a memory-mapped
        cache/<run>_M256_N4_s<stride>.npy (gitignored; resumable). The M = 16 set is the first 16 of the 256.
tune    on the validation runs (s4, stride 2): the objective of replay_weighting.tune (angular-velocity MSE summed
        over the 3 axes, mean over periods 50 and 100 ms at T_a = 50 ms) for every p0, p1 of P0_GRID x P1_GRID (and
        every shrinkage lambda of variant A), per method -> runs/gaussian_baseline/tune_<run>.json.
eval    on the test runs (s5, stride 1) with the parameters tuned on the s4 run of the same terrain: per origin and
        method, squared error, CRPS, 90 % coverage and predictive spread at t + T_a, averaged over the controller
        ticks of one period (50 and 100 ms) -> runs/gaussian_baseline/perorigin_<run>_s<stride>.npz.
check   stride 10, M = 16 (first 16 of 256), p0, p1 of ../model_comparison: the physical and MSE rows must equal
        ../model_comparison/raw/replay/unet_mse_all_<run>.json; the flow rows only need to be close.

Methods (step n + a predicted at tick n = 0 .. P-1, gyro known at steps 1 .. n):
  physical, mse          rollout, MSE U-Net L (held)
  flow16/256 mean        plain mean of the first 16 / all 256 candidates (held)
  flow16/256 eq8         eq. 8 weighted mean (proposal_weighting.py)
  gaussA                 Gaussian fitted to the 256 candidates (mean, covariance + lambda diag), conditioned on the gyro
  gaussB_r4/_r8          frozen MSE mean + trained low-rank covariance (train_gaussian.py), conditioned on the gyro
The Gaussian conditioning uses the eq. 8 noise model R_j = sigma_gyr^2 + p0 + j p1 per axis, independent steps.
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
sys.path.insert(0, str(ROOT / 'tools' / 'flow_predictor'))
sys.path.insert(0, str(ROOT / 'src' / 'gimbal_control'))
sys.path.insert(0, str(ROOT / 'paper_experiments' / 'multimodality'))
from dataset import checkpoint_mounting, find_runs, load_run, mounting_for  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from find_examples import Data, analyse  # noqa: E402
from gaussian_head import GaussianPredictor, condition_gaussian, gyro_noise_diag  # noqa: E402
from gimbal_control.proposal_weighting import log_weight_history  # noqa: E402
from replay_weighting import P0_GRID, P1_GRID, deterministic, rest_gyro_variance  # noqa: E402

VAL = ['gimbal_floor_s4', 'chopsticks_random_s4']
TEST = ['gimbal_floor_s5', 'chopsticks_random_s5']
VAL_OF = dict(zip(TEST, VAL))
PERIODS = (5, 10)                   # steps of 10 ms: 50, 100 ms
A = 5                               # T_a = 50 ms
TICKS = max(PERIODS)
M_BIG, M_SMALL, N_STEPS, SEED = 256, 16, 4, 0
LAMBDAS = [0.0, 1e-3, 1e-2, 1e-1]
GRID = [(p0, p1) for p0 in P0_GRID for p1 in P1_GRID if (p0, p1) != (0.0, 0.0)]   # as replay_weighting.tune
Z90 = 1.6448536269514722
OUT = ROOT / 'runs' / 'gaussian_baseline'
CACHE = HERE / 'cache'


def cache_path(run, stride):
    return CACHE / f'{run}_M{M_BIG}_N{N_STEPS}_s{stride}.npy'


# ------------------------------------------------------------------ predictive distributions -> metrics

def metrics_point(pred, y):
    """pred, y (B, 3) -> sq, crps (= |error|), cover (nan), sd (0)."""
    e = pred - y
    return {'sq': e ** 2, 'crps': np.abs(e), 'cover': np.full_like(e, np.nan), 'sd': np.zeros_like(e)}


def metrics_gauss(mean, var, y):
    """Closed-form CRPS of N(mean, var) and coverage of its central 90 % interval."""
    from scipy.stats import norm
    sd = np.sqrt(np.maximum(var, 1e-30))
    z = (y - mean) / sd
    crps = sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return {'sq': (mean - y) ** 2, 'crps': crps, 'cover': (np.abs(z) <= Z90).astype(float), 'sd': sd}


def metrics_samples(x, w, y, level=0.9):
    """Weighted samples x (B, K, 3), weights w (B, K) summing to 1, truth y (B, 3).

    CRPS = E_w|X - y| - 1/2 E_ww'|X - X'| (the weighted empirical distribution, i = i' included);
    coverage from weighted quantiles, cumulative weight at the sample midpoints (C_i - w_i / 2), linear in between.
    """
    w3 = np.broadcast_to(w[..., None], x.shape)
    order = np.argsort(x, axis=1)
    xs, ws = np.take_along_axis(x, order, 1), np.take_along_axis(w3, order, 1)
    c = np.cumsum(ws, axis=1)
    pair = 2 * np.sum(ws * xs * ((c - ws) - (1 - c)), axis=1)               # E_ww'|X - X'|
    mean = np.sum(w3 * x, axis=1)
    crps = np.sum(w3 * np.abs(x - y[:, None]), axis=1) - 0.5 * pair
    pos = c - ws / 2

    def quantile(q):
        k = x.shape[1]
        i1 = np.clip((pos < q).sum(1), 1, k - 1)[:, None]
        p_lo, p_hi = np.take_along_axis(pos, i1 - 1, 1)[:, 0], np.take_along_axis(pos, i1, 1)[:, 0]
        x_lo, x_hi = np.take_along_axis(xs, i1 - 1, 1)[:, 0], np.take_along_axis(xs, i1, 1)[:, 0]
        f = np.clip((q - p_lo) / np.maximum(p_hi - p_lo, 1e-300), 0, 1)
        return x_lo + f * (x_hi - x_lo)

    lo, hi = quantile((1 - level) / 2), quantile((1 + level) / 2)
    sd = np.sqrt(np.maximum(np.sum(w3 * (x - mean[:, None]) ** 2, axis=1), 0))
    return {'sq': (mean - y) ** 2, 'crps': crps, 'cover': ((y >= lo) & (y <= hi)).astype(float), 'sd': sd}


class Acc:
    """Per-tick metrics (B, TICKS, 3) of one chunk -> per-origin averages over the ticks of each period."""

    @staticmethod
    def periods(per_tick):
        """dict of (B, TICKS, 3) -> dict of (B, len(PERIODS), 3)."""
        return {k: np.stack([v[:, :P].mean(1) for P in PERIODS], 1) for k, v in per_tick.items()}


def ticks_point(preds, y):
    """preds (B, TICKS, 3) at the query steps, y (B, TICKS, 3)."""
    out = [metrics_point(preds[:, n], y[:, n]) for n in range(TICKS)]
    return {k: np.stack([o[k] for o in out], 1) for k in out[0]}


def eq8_ticks(x, truth, sigma2, p0, p1, full=True):
    """Eq. 8 on candidates x (B, K, F, 3): per tick the weighted mean at step n + a (and CRPS etc. if full)."""
    hist = np.exp(log_weight_history(x, truth[:, :TICKS - 1], sigma2, p0, p1))     # (B, TICKS, K)
    y = truth[:, A - 1:A - 1 + TICKS]                                              # (B, TICKS, 3)
    xq = x[:, :, A - 1:A - 1 + TICKS]                                              # (B, K, TICKS, 3)
    if not full:
        mean = np.einsum('bnk,bknd->bnd', hist, xq)
        return {'sq': (mean - y) ** 2}
    out = [metrics_samples(xq[:, :, n], hist[:, n], y[:, n]) for n in range(TICKS)]
    res = {k: np.stack([o[k] for o in out], 1) for k in out[0]}
    res['ess'] = np.repeat((1.0 / np.sum(hist ** 2, axis=-1))[..., None], 3, axis=-1)     # (B, TICKS, 3)
    return res


def gauss_ticks(mu, cov, truth, sigma2, p0, p1, full=True):
    """Gaussian over the horizon mu (B, D), cov (B, D, D) [rad/s, step-major], conditioned on the gyro at 1..n."""
    mu_t, cov_t = torch.as_tensor(mu, dtype=torch.float64), torch.as_tensor(cov, dtype=torch.float64)
    obs = torch.as_tensor(truth.reshape(len(truth), -1), dtype=torch.float64)
    means, vars_ = [], []
    for n in range(TICKS):
        q = np.arange(3) + 3 * (n + A - 1)
        m, c = condition_gaussian(mu_t, cov_t, obs[:, :3 * n], gyro_noise_diag(n, sigma2, p0, p1), q)
        means.append(m.numpy())
        vars_.append(torch.diagonal(c, dim1=1, dim2=2).numpy())
    mean, var = np.stack(means, 1), np.stack(vars_, 1)
    y = truth[:, A - 1:A - 1 + TICKS]
    if not full:
        return {'sq': (mean - y) ** 2}
    out = [metrics_gauss(mean[:, n], var[:, n], y[:, n]) for n in range(TICKS)]
    return {k: np.stack([o[k] for o in out], 1) for k in out[0]}


def fit_gauss(x):
    """Mean (B, D) and covariance (B, D, D) of candidates x (B, K, F, 3), flattened step-major."""
    flat = x.reshape(x.shape[0], x.shape[1], -1)
    mu = flat.mean(1)
    dev = flat - mu[:, None]
    return mu, np.einsum('bki,bkj->bij', dev, dev) / (x.shape[1] - 1)


def shrink(cov, lam):
    if lam == 0:
        return cov
    d = np.diagonal(cov, axis1=1, axis2=2)
    return cov + lam * np.einsum('bi,ij->bij', d, np.eye(cov.shape[1]))


# ------------------------------------------------------------------ data

class Ctx:
    """Models and paths shared by the stages."""

    def __init__(self, a):
        torch.set_num_threads(a.threads)
        self.a = a
        self.flow, self.cfg, self.ck = load_checkpoint(a.flow, torch.device('cpu'))
        self.det, cfg_d, ck_d = load_checkpoint(a.det, torch.device('cpu'))
        assert self.ck.get('objective', 'flow') == 'flow' and ck_d['objective'] == 'mse' and self.cfg == cfg_d
        self.mounting = checkpoint_mounting(self.ck, a.mounting)
        self.gauss = {}
        for path in a.gauss or []:
            model, cfg_g, ck_g = GaussianPredictor.load(path)
            assert cfg_g == self.cfg, f'{path}: different windows'
            self.gauss[f'gaussB_r{ck_g["head_args"]["rank"]}'] = model

    def load(self, run_name, stride):
        d_dir = find_runs(self.a.data, [run_name])[0]
        run = load_run(d_dir, mounting_for(self.mounting, d_dir.name))
        d = Data(run, self.cfg)
        return d, np.arange(0, len(d.t), stride), rest_gyro_variance(run)

    def samples(self, run_name, stride):
        path = cache_path(run_name, stride)
        meta = json.loads(path.with_suffix('.json').read_text())
        if meta['done'] != meta['origins'] or meta['flow'] != str(Path(self.a.flow).resolve()):
            raise SystemExit(f'{path}: incomplete or from another flow model, run the sample stage')
        return np.load(path, mmap_mode='r')

    def gauss_b(self, name, d, o):
        """Variant B prediction over the horizon (B, D), (B, D, D) in rad/s for origins o."""
        with torch.no_grad():
            res, cov = self.gauss[name].predict(d.context[o])
        return (d.phys[o] + res.double().numpy()).reshape(len(o), -1), cov.double().numpy()


def sample_stage(c):
    a = c.a
    CACHE.mkdir(exist_ok=True)
    for run_name in a.runs:
        d, origins, _ = c.load(run_name, a.stride)
        path = cache_path(run_name, a.stride)
        meta_path = path.with_suffix('.json')
        F = c.cfg.horizon
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta['flow'] != str(Path(a.flow).resolve()) or meta['origins'] != len(origins):
                raise SystemExit(f'{path} exists for another model or origin set; delete it first')
            mm = np.load(path, mmap_mode='r+')
        else:
            meta = {'flow': str(Path(a.flow).resolve()), 'M': M_BIG, 'N': N_STEPS, 'seed': SEED, 'stride': a.stride,
                    'origins': len(origins), 'done': 0, 'batch': a.batch}
            mm = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(origins), M_BIG, F, 3))
            meta_path.write_text(json.dumps(meta))
        # one noise draw per batch of origins, from a generator seeded per batch: resumable and reproducible
        t0 = time.time()
        for b0 in range(meta['done'], len(origins), meta['batch']):
            o = origins[b0:b0 + meta['batch']]
            gen = torch.Generator().manual_seed(SEED * 1_000_003 + b0)
            noise = torch.randn((len(o), M_BIG, F, 3), generator=gen)
            with torch.no_grad():
                res = c.flow.sample(d.context[o], M_BIG, N_STEPS, noise=noise).numpy()
            mm[b0:b0 + len(o)] = (d.phys[o][:, None] + res).astype(np.float32)
            meta['done'] = b0 + len(o)
            if (b0 // meta['batch']) % 20 == 0 or meta['done'] == len(origins):
                mm.flush()
                meta_path.write_text(json.dumps(meta))
                el = time.time() - t0
                print(f'{run_name}: {meta["done"]}/{len(origins)} origins, {el:.0f} s', flush=True)
        mm.flush()
        meta_path.write_text(json.dumps(meta))
        del mm


# ------------------------------------------------------------------ tune / eval

def chunks(n, size):
    for s in range(0, n, size):
        yield slice(s, min(s + size, n))


def objective(sq_per_tick):
    """replay_weighting.omega_mse from per-tick squared errors (B, TICKS, 3): sum (B,) per period stacked -> sums."""
    return np.stack([sq_per_tick[:, :P].mean(1).sum(-1) for P in PERIODS], 1)       # (B, len(PERIODS))


def tune_stage(c):
    a = c.a
    OUT.mkdir(parents=True, exist_ok=True)
    for run_name in a.runs or VAL:
        d, origins, sigma2 = c.load(run_name, a.stride)
        smp = c.samples(run_name, a.stride)
        det_all = deterministic(c.det, d.context)
        sums, n_tot, t0 = {}, 0, time.time()

        def add(key, sq):
            sums[key] = sums.get(key, 0) + objective(sq).sum(0)

        for sl in chunks(len(origins), a.chunk):
            o = origins[sl]
            x = np.asarray(smp[sl], dtype=np.float64)
            truth = d.truth[o]
            y = truth[:, A - 1:A - 1 + TICKS]
            q = slice(A - 1, A - 1 + TICKS)
            add('physical', (d.phys[o, q] - y) ** 2)
            add('mse', (d.phys[o, q] + det_all[o, q] - y) ** 2)
            for M in (M_SMALL, M_BIG):
                add(f'flow{M} mean', (x[:, :M, q].mean(1) - y) ** 2)
                for p0, p1 in GRID:
                    add(f'flow{M} eq8|{p0}|{p1}', eq8_ticks(x[:, :M], truth, sigma2, p0, p1, full=False)['sq'])
            mu, cov = fit_gauss(x)
            for lam in LAMBDAS:
                cl = shrink(cov, lam)
                for p0, p1 in GRID:
                    add(f'gaussA|{lam}|{p0}|{p1}', gauss_ticks(mu, cl, truth, sigma2, p0, p1, full=False)['sq'])
            for name in c.gauss:
                mu_b, cov_b = c.gauss_b(name, d, o)
                for p0, p1 in GRID:
                    add(f'{name}|{p0}|{p1}', gauss_ticks(mu_b, cov_b, truth, sigma2, p0, p1, full=False)['sq'])
            n_tot += len(o)
            print(f'{run_name}: {n_tot}/{len(origins)} origins, {time.time() - t0:.0f} s', flush=True)
        obj = {k: float(v.mean() / n_tot) for k, v in sums.items()}
        best = {}
        for k, v in obj.items():
            method, *par = k.split('|')
            if par and (method not in best or v < best[method]['objective']):
                best[method] = {'objective': v, **dict(zip(['lambda', 'p0', 'p1'][-len(par):],
                                                          map(float, par)))}
        for m in ('physical', 'mse', f'flow{M_SMALL} mean', f'flow{M_BIG} mean'):
            best[m] = {'objective': obj[m]}
        out = OUT / f'tune_{run_name}.json'
        out.write_text(json.dumps({'run': run_name, 'stride': a.stride, 'origins': len(origins),
                                   'sigma_gyr2': sigma2.tolist(), 'objective': obj, 'best': best}, indent=1))
        print(json.dumps(best, indent=1))
        print(out)


def tuned(run_name, method):
    """Parameters of a method tuned on the s4 run of the same terrain."""
    t = json.loads((OUT / f'tune_{VAL_OF[run_name]}.json').read_text())['best'][method]
    return {k: v for k, v in t.items() if k != 'objective'}


def eval_run(c, run_name, stride, params, smp=None):
    """Per-origin metrics of all methods; params: {method: {p0, p1[, lambda]}}."""
    a = c.a
    d, origins, sigma2 = c.load(run_name, stride)
    smp = c.samples(run_name, stride) if smp is None else smp
    det_all = deterministic(c.det, d.context)
    res, info, t0 = {}, {}, time.time()

    def put(store, key, val):
        store.setdefault(key, []).append(val)

    for sl in chunks(len(origins), a.chunk):
        o = origins[sl]
        x = np.asarray(smp[sl], dtype=np.float64)
        truth = d.truth[o]
        y = truth[:, A - 1:A - 1 + TICKS]
        q = slice(A - 1, A - 1 + TICKS)
        per = {'physical': ticks_point(d.phys[o, q], y), 'mse': ticks_point(d.phys[o, q] + det_all[o, q], y)}
        for M in (M_SMALL, M_BIG):
            uni = [metrics_samples(x[:, :M, A - 1 + n], np.full((len(o), M), 1.0 / M), y[:, n]) for n in range(TICKS)]
            per[f'flow{M} mean'] = {k: np.stack([u[k] for u in uni], 1) for k in uni[0]}
            p = params[f'flow{M} eq8']
            per[f'flow{M} eq8'] = eq8_ticks(x[:, :M], truth, sigma2, p['p0'], p['p1'])
        mu, cov = fit_gauss(x)
        p = params['gaussA']
        per['gaussA'] = gauss_ticks(mu, shrink(cov, p['lambda']), truth, sigma2, p['p0'], p['p1'])
        for name in c.gauss:
            mu_b, cov_b = c.gauss_b(name, d, o)
            p = params[name]
            per[name] = gauss_ticks(mu_b, cov_b, truth, sigma2, p['p0'], p['p1'])
        for m, v in per.items():
            for k, arr in Acc.periods(v).items():
                put(res, f'{m}/{k}', arr.astype(np.float32))
        # subsets from the M = 16 candidates (find_examples.analyse), with the flow16 eq8 parameters
        p = params[f'flow{M_SMALL} eq8']
        an = analyse(d, o, x[:, :M_SMALL], det_all, sigma2, p['p0'], p['p1'], PERIODS[0], A)
        for k in ('t', 'since_step', 'score', 'frac_min', 'cmd_const', 'sq_flow eq.8', 'sq_det'):
            put(info, k, an[k])
        print(f'{run_name}: {sl.stop}/{len(origins)} origins, {time.time() - t0:.0f} s', flush=True)
    out = {k: np.concatenate(v) for k, v in res.items()}
    out.update({f'info/{k}': np.concatenate(v) for k, v in info.items()})
    # find_examples.analyse and this harness must agree on the flow16 eq8 yaw error at the first period
    assert np.allclose(out['info/sq_flow eq.8'], out[f'flow{M_SMALL} eq8/sq'][:, 0, 2], rtol=1e-4, atol=1e-9)
    assert np.allclose(out['info/sq_det'], out['mse/sq'][:, 0, 2], rtol=1e-4, atol=1e-9)
    return out, origins


def eval_stage(c):
    a = c.a
    for run_name in a.runs or TEST:
        methods = [f'flow{M_SMALL} eq8', f'flow{M_BIG} eq8', 'gaussA', *c.gauss]
        params = {m: tuned(run_name, m) for m in methods}
        print(run_name, params, flush=True)
        out, origins = eval_run(c, run_name, a.stride, params)
        path = OUT / f'perorigin_{run_name}_s{a.stride}.npz'
        np.savez_compressed(path, origins=origins, params=json.dumps(params), stride=a.stride, **out)
        print(path)


def check_stage(c):
    a = c.a
    for run_name in TEST:
        ref = json.loads((HERE.parent / 'model_comparison' / 'raw' / 'replay' / f'unet_mse_all_{run_name}.json').read_text())
        m16 = json.loads((HERE.parent / 'model_comparison' / 'raw' / 'replay' / f'unet_m_all_M16_{run_name}.json').read_text())
        p = {'p0': m16['p0'], 'p1': m16['p1']}
        params = {f'flow{M_SMALL} eq8': p, f'flow{M_BIG} eq8': p, 'gaussA': {**p, 'lambda': 0.0},
                  **{name: p for name in c.gauss}}
        out, origins = eval_run(c, run_name, 10, params)
        print(f'\n{run_name}: stride 10, {len(origins)} origins, p0 {p["p0"]}, p1 {p["p1"]} (from model_comparison M16)')
        ok = True
        for i, P in enumerate(PERIODS):
            key = f'{P * 10}ms/{A * 10}ms'
            for mine, theirs in (('physical', 'physical'), ('mse', 'det')):
                r = np.sqrt(out[f'{mine}/sq'][:, i].astype(np.float64).mean(0))
                exact = np.allclose(r, ref['rmse'][key][theirs], rtol=1e-5, atol=0)
                ok &= exact
                print(f'  {key} {mine:10s} mine {np.round(r * 1e3, 3)} ref {np.round(np.array(ref["rmse"][key][theirs]) * 1e3, 3)} '
                      f'{"OK" if exact else "MISMATCH"}')
            r = np.sqrt(out[f'flow{M_SMALL} eq8/sq'][:, i].astype(np.float64).mean(0))
            print(f'  {key} flow16 eq8 mine {np.round(r * 1e3, 1)} ref (another noise draw) '
                  f'{np.round(np.array(m16["rmse"][key]["flow eq.8"]) * 1e3, 1)}')
            for m in ('flow16 mean', 'flow256 mean', 'flow256 eq8', 'gaussA', *c.gauss):
                r = np.sqrt(out[f'{m}/sq'][:, i].astype(np.float64).mean(0))
                print(f'  {key} {m:12s} {np.round(r * 1e3, 1)}')
        print('physical and MSE rows', 'reproduced exactly' if ok else 'NOT reproduced')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('stage', choices=['sample', 'tune', 'eval', 'check'])
    p.add_argument('--runs', nargs='+')
    p.add_argument('--stride', type=int)
    p.add_argument('--flow', default=str(ROOT / 'runs/unet_m_all/best.pt'))
    p.add_argument('--det', default=str(ROOT / 'runs/unet_mse_all/best.pt'))
    p.add_argument('--gauss', nargs='*', default=[], help='train_gaussian.py checkpoints (variant B)')
    p.add_argument('--data', nargs='+', default=[str(ROOT / 'data/no_paper'), str(ROOT / 'bags')])
    p.add_argument('--mounting', default=str(ROOT / 'tools/flow_predictor/imu_a_mountings.yaml'))
    p.add_argument('--batch', type=int, default=32, help='origins per sampling batch')
    p.add_argument('--chunk', type=int, default=512, help='origins per evaluation chunk')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if a.stride is None:
        a.stride = {'sample': None, 'tune': 2, 'eval': 1, 'check': 10}[a.stage]
    if a.stage == 'sample' and (not a.runs or a.stride is None):
        raise SystemExit('sample needs --runs and --stride')
    if a.stage == 'tune' and any(r in TEST for r in (a.runs or [])):
        raise SystemExit('never tune on the test runs')
    c = Ctx(a)
    {'sample': sample_stage, 'tune': tune_stage, 'eval': eval_stage, 'check': check_stage}[a.stage](c)


if __name__ == '__main__':
    main()
