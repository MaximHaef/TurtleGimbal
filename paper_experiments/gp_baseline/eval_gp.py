#!/usr/bin/env python3
"""Physical model + Gaussian-process residual over time, conditioned on the IMU A gyro, in the replay timing of
replay_weighting.py (same origins, ticks and metrics as ../gaussian_baseline/eval_conditioning.py).

    python3 paper_experiments/gp_baseline/eval_gp.py fit        # hyperparameters on the training runs (marginal likelihood)
    python3 paper_experiments/gp_baseline/eval_gp.py tune       # kernel, history length, extra noise on s4 (stride 2)
    python3 paper_experiments/gp_baseline/eval_gp.py eval       # s5, stride 1 -> per-origin metrics
    python3 paper_experiments/gp_baseline/eval_gp.py summary    # RMSE, CRPS, coverage, paired block-bootstrap intervals

Model, per axis a (independent axes):
    omega_a(t_k + s) = phys_a(s) + r_a(s),   r_a ~ GP(mu_a, Matern_nu(sigma_f^2, ell)),   y = r + eps,  eps ~ N(0, sigma_n^2)
phys is the rollout of eq. (6) (zero for wx, wy; for wz it starts from the newest IMU A wz, w0). The residual is
observed at the last h IMU A samples before t_k (gyro minus (0, 0, w0); the newest wz residual is 0 by construction)
and, at controller tick n, at the horizon steps 1..n with extra noise p0 + j p1 on top of sigma_n^2 (the eq. 8
inflation; (0, 0) allowed, since the GP has its own measurement noise). The prediction for step n + a is the
posterior mean, its variance the posterior variance of the measurement (for CRPS and coverage).

Fit: per axis, nu in {3/2, 5/2} and h in H_GRID, (sigma_f^2, ell, sigma_n^2, mu) maximize the marginal likelihood of
the windows of the training runs (every 10th), each a vector of the last h past and the F future residuals, windows
taken as independent. Fitting per h matters for wz: its past residual (gyro - w0) still holds the previous transient,
which the rollout removes from the future part.
Tune (validation runs s4, per terrain, never s5): per axis nu, h in H_GRID and (p0, p1), with the objective of
replay_weighting.tune (MSE at T_a = 50 ms, mean over periods 50 and 100 ms; it is a sum over the axes, so per-axis
choices minimize it jointly).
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
sys.path.insert(0, str(ROOT / 'paper_experiments' / 'gaussian_baseline'))
from dataset import checkpoint_mounting, find_runs, load_run, make_windows, mounting_for  # noqa: E402
from eval_conditioning import A, PERIODS, TICKS, Acc, metrics_gauss, metrics_point  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from find_examples import Data  # noqa: E402
from gaussian_head import condition_gaussian  # noqa: E402
from replay_weighting import P0_GRID, P1_GRID, deterministic  # noqa: E402

SETTINGS = {
    'all': {'ckpt': 'runs/unet_m_all/best.pt', 'det': 'runs/unet_mse_all/best.pt',
            'mounting': 'tools/flow_predictor/imu_a_mountings.yaml',
            'train': ['gimbal_floor_s1', 'gimbal_floor_s2', 'gimbal_floor_s3', 'chopsticks_s1', 'chopsticks_random_s1',
                      'chopsticks_random_s2', 'chopsticks_random_s3'],
            'val': ['gimbal_floor_s4', 'chopsticks_random_s4'], 'test': ['gimbal_floor_s5', 'chopsticks_random_s5']},
    'floor': {'ckpt': 'runs/unet_m/best.pt', 'det': 'runs/unet_mse/best.pt', 'mounting': None,
              'train': ['gimbal_floor_s1', 'gimbal_floor_s2', 'gimbal_floor_s3'],
              'val': ['gimbal_floor_s4'], 'test': ['gimbal_floor_s5']},
}
NUS = (1.5, 2.5)
H_GRID = (1, 3, 10, 30)
GRID = [(p0, p1) for p0 in P0_GRID for p1 in P1_GRID]          # (0, 0) included
FIT_STRIDE = 10
AXES = ('wx', 'wy', 'wz')
BLOCK_S, N_BOOT, SEED = 1.0, 1000, 0
SINCE_BINS = [(0, 0.2), (0.2, 0.4), (0.4, np.inf)]


# ------------------------------------------------------------------ GP

def matern(d, nu):
    """Matern correlation of distances d >= 0 in units of the length scale."""
    if nu == 1.5:
        s = np.sqrt(3.0) * d
        return (1 + s) * torch.exp(-s)
    if nu == 2.5:
        s = np.sqrt(5.0) * d
        return (1 + s + s * s / 3) * torch.exp(-s)
    raise ValueError(nu)


def prior(times, hp, nu):
    """Mean (B, D) and covariance (B, D, D) of the measured residual at times (B, D) [s]."""
    t = torch.as_tensor(times, dtype=torch.float64)
    d = (t[:, :, None] - t[:, None, :]).abs() / hp['ell']
    cov = hp['sf2'] * matern(d, nu) + hp['sn2'] * torch.eye(t.shape[1], dtype=torch.float64)
    return torch.full(t.shape, float(hp['mu']), dtype=torch.float64), cov


def fit_axis(times, y, nu, iters=200):
    """Maximum marginal likelihood of windows y (N, D) at times (N, D): sigma_f^2, ell, sigma_n^2, mu."""
    t = torch.as_tensor(times, dtype=torch.float64)
    yy = torch.as_tensor(y, dtype=torch.float64)
    v = float(yy.var())
    p = torch.tensor([np.log(0.9 * v), np.log(0.05), np.log(0.1 * v), float(yy.mean())], dtype=torch.float64,
                     requires_grad=True)
    eye = torch.eye(t.shape[1], dtype=torch.float64)
    dist = (t[:, :, None] - t[:, None, :]).abs()

    def nll():
        sf2, ell, sn2, mu = p[0].exp(), p[1].exp(), p[2].exp(), p[3]
        cov = sf2 * matern(dist / ell, nu) + sn2 * eye
        chol = torch.linalg.cholesky(cov)
        r = (yy - mu)[..., None]
        alpha = torch.cholesky_solve(r, chol)
        logdet = 2 * torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(1)
        return (0.5 * (r * alpha).sum((1, 2)) + 0.5 * logdet).mean() / t.shape[1]

    opt = torch.optim.LBFGS([p], lr=0.5, max_iter=iters, line_search_fn='strong_wolfe', tolerance_grad=1e-10,
                            tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        loss = float(nll())
    q = p.detach().tolist()
    sf2, ell, sn2, mu = np.exp(q[0]), np.exp(q[1]), np.exp(q[2]), q[3]
    return {'sf2': sf2, 'ell': ell, 'sn2': sn2, 'mu': mu, 'nll_per_dim': loss}


def after_history(past_t, past_y, F, dt, hp, nu, h):
    """GP over the F future measured residuals given the last h past ones: mean (B, F), cov (B, F, F)."""
    B = past_t.shape[0]
    fut_t = np.broadcast_to(dt * np.arange(1, F + 1), (B, F))
    times = np.concatenate([past_t[:, -h:], fut_t], 1)
    mu, cov = prior(times, hp, nu)
    return condition_gaussian(mu, cov, torch.as_tensor(past_y[:, -h:], dtype=torch.float64), np.zeros(h),
                              np.arange(h, h + F))


def ticks(mean_f, cov_f, fut_y, p0, p1):
    """Per tick n = 0..TICKS-1: posterior mean and variance at step n + a given steps 1..n. (B, TICKS) each."""
    obs = torch.as_tensor(fut_y, dtype=torch.float64)
    means, vars_ = [], []
    for n in range(TICKS):
        r = p0 + p1 * np.arange(1, n + 1)
        m, c = condition_gaussian(mean_f, cov_f, obs[:, :n], r, [n + A - 1])
        means.append(m[:, 0].numpy())
        vars_.append(c[:, 0, 0].numpy())
    return np.stack(means, 1), np.stack(vars_, 1)


# ------------------------------------------------------------------ data

class Ctx:
    def __init__(self, a):
        torch.set_num_threads(a.threads)
        self.a = a
        s = SETTINGS[a.setting]
        self.s = s
        _, self.cfg, ck = load_checkpoint(ROOT / s['ckpt'], torch.device('cpu'))
        self.mounting = checkpoint_mounting(ck, str(ROOT / s['mounting']) if s['mounting'] else None)
        self.det = load_checkpoint(ROOT / s['det'], torch.device('cpu'))[0]
        self.out = ROOT / 'runs' / 'gp_baseline' / a.setting
        self.out.mkdir(parents=True, exist_ok=True)

    def load(self, run_name):
        """Windows of one run: Data plus the past residuals (B, H, 3) and their times relative to t_k (B, H)."""
        d_dir = find_runs([ROOT / 'data/no_paper', ROOT / 'bags'], [run_name])[0]
        run = load_run(d_dir, mounting_for(self.mounting, d_dir.name))
        d = Data(run, self.cfg)
        it, gyro, H = run['imu_t'], run['gyro'], self.cfg.history
        i_last = np.searchsorted(it, d.t, side='right') - 1
        idx = i_last[:, None] + np.arange(-H + 1, 1)
        base = np.zeros((len(d.t), 1, 3))
        base[:, 0, 2] = gyro[i_last, 2]                      # w0 of the rollout
        d.past_t = it[idx] - d.t[:, None]
        d.past_y = gyro[idx] - base
        d.fut_y = d.truth - d.phys
        w = make_windows(run, self.cfg)
        assert np.array_equal(w['t'], d.t)
        d.features = cmd_features(w['u_hist'], w['v'], gyro[idx])
        assert np.all(d.phys[..., :2] == 0) and np.all(d.past_t <= 0)
        return d


def fit_stage(c):
    """Hyperparameters per axis, nu and history length h, each on the layout it is used with (last h past, F future)."""
    F, dt = c.cfg.horizon, c.cfg.dt
    parts = [c.load(r) for r in c.s['train']]
    sel = [np.arange(0, len(d.t), FIT_STRIDE) for d in parts]
    fut_t = [np.broadcast_to(dt * np.arange(1, F + 1), (len(o), F)) for o in sel]
    out = {'train': c.s['train'], 'windows': int(sum(len(o) for o in sel)), 'stride': FIT_STRIDE, 'hp': {}}
    for ax, name in enumerate(AXES):
        for nu in NUS:
            for h in H_GRID:
                times = np.concatenate([np.concatenate([d.past_t[o, -h:], ft], 1) for d, o, ft in zip(parts, sel, fut_t)])
                y = np.concatenate([np.concatenate([d.past_y[o, -h:, ax], d.fut_y[o, :, ax]], 1)
                                    for d, o in zip(parts, sel)])
                t0 = time.time()
                hp = fit_axis(times, y, nu)
                out['hp'].setdefault(name, {}).setdefault(str(nu), {})[str(h)] = hp
                print(f'{name} nu {nu} h {h:2d}: sigma_f {np.sqrt(hp["sf2"]) * 1e3:6.1f} mrad/s, ell {hp["ell"] * 1e3:5.1f} ms, '
                      f'sigma_n {np.sqrt(hp["sn2"]) * 1e3:5.2f} mrad/s, mu {hp["mu"] * 1e3:+.2f} mrad/s, '
                      f'NLL/dim {hp["nll_per_dim"]:.4f} ({time.time() - t0:.0f} s)', flush=True)
    (c.out / 'hp.json').write_text(json.dumps(out, indent=1))
    print(c.out / 'hp.json')


def hyper(c):
    return json.loads((c.out / 'hp.json').read_text())['hp']


def chunks(n, size):
    for s in range(0, n, size):
        yield slice(s, min(s + size, n))


def tune_stage(c):
    hps, F, dt = hyper(c), c.cfg.horizon, c.cfg.dt
    for run_name in c.s['val']:
        d = c.load(run_name)
        origins = np.arange(0, len(d.t), c.a.stride)
        sums, t0 = {}, time.time()
        for sl in chunks(len(origins), c.a.chunk):
            o = origins[sl]
            for ax, name in enumerate(AXES):
                y = d.truth[o, A - 1:A - 1 + TICKS, ax]
                ph = d.phys[o, A - 1:A - 1 + TICKS, ax]
                for nu in NUS:
                    for h in H_GRID:
                        mf, cf = after_history(d.past_t[o], d.past_y[o, :, ax], F, dt, hps[name][str(nu)][str(h)], nu, h)
                        for p0, p1 in GRID:
                            mean, _ = ticks(mf, cf, d.fut_y[o, :, ax], p0, p1)
                            sq = (ph + mean - y) ** 2
                            key = (name, nu, h, p0, p1)
                            sums[key] = sums.get(key, 0) + sum(sq[:, :P].mean(1).sum() for P in PERIODS) / len(PERIODS)
            print(f'{run_name}: {sl.stop}/{len(origins)} origins, {time.time() - t0:.0f} s', flush=True)
        best = {}
        for (name, nu, h, p0, p1), v in sums.items():
            v = float(v / len(origins))
            if name not in best or v < best[name]['objective']:
                best[name] = {'objective': v, 'nu': nu, 'h': h, 'p0': p0, 'p1': p1}
        table = {f'{k[0]}|{k[1]}|{k[2]}|{k[3]}|{k[4]}': float(v / len(origins)) for k, v in sums.items()}
        out = c.out / f'tune_{run_name}.json'
        out.write_text(json.dumps({'run': run_name, 'stride': c.a.stride, 'origins': int(len(origins)),
                                   'best': best, 'objective': table}, indent=1))
        print(json.dumps(best, indent=1))
        print(out)


def eval_stage(c):
    hps, F, dt = hyper(c), c.cfg.horizon, c.cfg.dt
    for run_name, val_name in zip(c.s['test'], c.s['val']):
        best = json.loads((c.out / f'tune_{val_name}.json').read_text())['best']
        print(run_name, 'parameters from', val_name, best, flush=True)
        d = c.load(run_name)
        origins = np.arange(0, len(d.t), c.a.stride)
        det_all = deterministic(c.det, d.context)
        res, t0 = {}, time.time()
        for sl in chunks(len(origins), c.a.chunk):
            o = origins[sl]
            y = d.truth[o, A - 1:A - 1 + TICKS]
            q = slice(A - 1, A - 1 + TICKS)
            mean, var = np.zeros(y.shape), np.zeros(y.shape)
            for ax, name in enumerate(AXES):
                b = best[name]
                mf, cf = after_history(d.past_t[o], d.past_y[o, :, ax], F, dt, hps[name][str(b['nu'])][str(b['h'])], b['nu'], b['h'])
                mean[..., ax], var[..., ax] = ticks(mf, cf, d.fut_y[o, :, ax], b['p0'], b['p1'])
            mean += d.phys[o, q]
            per = {'gp': [metrics_gauss(mean[:, n], var[:, n], y[:, n]) for n in range(TICKS)],
                   'physical': [metrics_point(d.phys[o, A - 1 + n], y[:, n]) for n in range(TICKS)],
                   'mse': [metrics_point(d.phys[o, A - 1 + n] + det_all[o, A - 1 + n], y[:, n]) for n in range(TICKS)]}
            for m, lst in per.items():
                stacked = {k: np.stack([x[k] for x in lst], 1) for k in lst[0]}
                for k, arr in Acc.periods(stacked).items():
                    res.setdefault(f'{m}/{k}', []).append(arr.astype(np.float32))
            print(f'{run_name}: {sl.stop}/{len(origins)} origins, {time.time() - t0:.0f} s', flush=True)
        out = {k: np.concatenate(v) for k, v in res.items()}
        path = c.out / f'perorigin_{run_name}_s{c.a.stride}.npz'
        np.savez_compressed(path, origins=origins, t=d.t[origins], params=json.dumps(best), **out)
        for i, P in enumerate(PERIODS):
            print(f'  period {P * 10} ms, yaw RMSE mrad/s: ' + ', '.join(
                f'{m} {np.sqrt(out[f"{m}/sq"][:, i, 2].astype(np.float64).mean()) * 1e3:.1f}' for m in per))
        print(path)



# ------------------------------------------------------------------ empirical prior (bound for any context-free kernel)

def emp_layout(d, o, h):
    """Vectors [last h past residuals (3 axes, sample-major), F future residuals (3 axes, step-major)] (B, 3h + 3F)."""
    return np.concatenate([d.past_y[o, -h:].reshape(len(o), -1), d.fut_y[o].reshape(len(o), -1)], 1)


def emp_fit_stage(c):
    """Mean and covariance of the residual vectors of all training windows, per history length h (joint over axes and
    steps, no kernel): the best context-free Gaussian prior in the maximum-likelihood sense."""
    parts = [c.load(r) for r in c.s['train']]
    out = {}
    for h in H_GRID:
        x = np.concatenate([emp_layout(d, np.arange(len(d.t)), h) for d in parts])
        out[f'mu_{h}'], out[f'cov_{h}'] = x.mean(0), np.cov(x, rowvar=False)
        print(f'h {h}: {len(x)} windows, dim {x.shape[1]}, yaw sd at step a: '
              f'{np.sqrt(out[f"cov_{h}"][3 * h + 3 * (A - 1) + 2, 3 * h + 3 * (A - 1) + 2]) * 1e3:.1f} mrad/s', flush=True)
    np.savez(c.out / 'emp_prior.npz', **out)
    print(c.out / 'emp_prior.npz')


def emp_ticks(mu, cov, x, h, p0, p1):
    """Per tick n: condition the shared prior on the past (3h) and the future steps 1..n (3n), query step n + a.
    One gain matrix per tick for all origins. Returns mean, var (B, TICKS, 3) of the residual."""
    means, vars_ = [], []
    for n in range(TICKS):
        no = 3 * h + 3 * n
        q = 3 * h + 3 * (n + A - 1) + np.arange(3)
        r = np.concatenate([np.zeros(3 * h), p0 + p1 * np.repeat(np.arange(1, n + 1), 3)])
        s_oo = cov[:no, :no] + np.diag(r + 1e-9)            # jitter: the newest wz past residual is 0 by construction
        gain = np.linalg.solve(s_oo, cov[:no, q]).T                    # (3, no)
        means.append(mu[q] + (x[:, :no] - mu[:no]) @ gain.T)
        vars_.append(np.broadcast_to(np.diag(cov[np.ix_(q, q)] - gain @ cov[:no, q]), (len(x), 3)))
    return np.stack(means, 1), np.stack(vars_, 1)


def emp_tune_stage(c):
    z = np.load(c.out / 'emp_prior.npz')
    for run_name in c.s['val']:
        d = c.load(run_name)
        o = np.arange(0, len(d.t), c.a.stride)
        y, ph = d.truth[o, A - 1:A - 1 + TICKS], d.phys[o, A - 1:A - 1 + TICKS]
        obj = {}
        for h in H_GRID:
            x = emp_layout(d, o, h)
            for p0, p1 in GRID:
                mean, _ = emp_ticks(z[f'mu_{h}'], z[f'cov_{h}'], x, h, p0, p1)
                sq = (ph + mean - y) ** 2
                obj[(h, p0, p1)] = float(np.mean([sq[:, :P].mean(1).sum(-1).mean() for P in PERIODS]))
        (h, p0, p1), v = min(obj.items(), key=lambda kv: kv[1])
        best = {'objective': v, 'h': h, 'p0': p0, 'p1': p1}
        out = c.out / f'emp_tune_{run_name}.json'
        out.write_text(json.dumps({'run': run_name, 'stride': c.a.stride, 'best': best,
                                   'objective': {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in obj.items()}}, indent=1))
        print(run_name, best, out, flush=True)


def emp_eval_stage(c):
    z = np.load(c.out / 'emp_prior.npz')
    for run_name, val_name in zip(c.s['test'], c.s['val']):
        b = json.loads((c.out / f'emp_tune_{val_name}.json').read_text())['best']
        d = c.load(run_name)
        o = np.arange(0, len(d.t), c.a.stride)
        y, ph = d.truth[o, A - 1:A - 1 + TICKS], d.phys[o, A - 1:A - 1 + TICKS]
        mean, var = emp_ticks(z[f'mu_{b["h"]}'], z[f'cov_{b["h"]}'], emp_layout(d, o, b['h']), b['h'], b['p0'], b['p1'])
        per = [metrics_gauss(ph[:, n] + mean[:, n], var[:, n], y[:, n]) for n in range(TICKS)]
        stacked = Acc.periods({k: np.stack([x[k] for x in per], 1) for k in per[0]})
        path = c.out / f'perorigin_{run_name}_s{c.a.stride}_emp.npz'
        np.savez_compressed(path, origins=o, params=json.dumps(b), **{f'gpemp/{k}': v.astype(np.float32)
                                                                      for k, v in stacked.items()})
        print(run_name, b, 'yaw RMSE 50 / 100 ms:',
              [round(float(np.sqrt(stacked['sq'][:, i, 2].mean()) * 1e3), 1) for i in range(len(PERIODS))], path)



# ------------------------------------------------------------------ GP with command inputs (matrix-normal / ICM)

FEATURES = ['w_cmd(0)', 'w_cmd(-60ms)', 'w_cmd(-140ms)', 'w_cmd(-280ms)', 'v_cmd(0)', 'v_cmd(-140ms)', 'v_cmd(-280ms)',
            'wz(0)', 'wz(-30ms)', 'v_odom', 'wy(0)', 'wy(-30ms)', 'wx(0)']
N_FIT, N_PRED = 3000, 8000


def cmd_features(u_hist, v, imu_hist):
    """Features (B, 13): commands at lags 0, 3, 7, 14 (50 Hz), measured state (IMU A at 0 and -3 samples, odometry)."""
    c = u_hist[:, ::-1]                                      # newest first
    return np.stack([c[:, 0, 1], c[:, 3, 1], c[:, 7, 1], c[:, 14, 1], c[:, 0, 0], c[:, 7, 0], c[:, 14, 0],
                     imu_hist[:, -1, 2], imu_hist[:, -4, 2], v, imu_hist[:, -1, 1], imu_hist[:, -4, 1],
                     imu_hist[:, -1, 0]], 1)


def rbf(xa, xb, ell):
    xa, xb = xa / ell, xb / ell
    d2 = (xa * xa).sum(1)[:, None] + (xb * xb).sum(1)[None] - 2 * xa @ xb.T
    return torch.exp(-0.5 * d2.clamp_min(0))


class CmdGP:
    """Y (N, D) = m + E, vec(E) ~ N(0, (K_x + s I) kron B): K_x ARD-RBF with unit variance over the standardized
    features, B the output covariance over the 60 future residuals (F steps x 3 axes, step-major). Given ell, s the
    ML estimate of B is (Y - m)^T (K_x + s I)^-1 (Y - m) / N; ell, s maximize the profile likelihood.
    Prediction at x*: mean m + k*^T (K_x + s I)^-1 (Y - m), covariance c(x*) B, c = 1 + s - k*^T (K_x + s I)^-1 k*."""

    def __init__(self, x, y, f_mean, f_std):
        self.f_mean, self.f_std = f_mean, f_std
        self.x = torch.as_tensor((x - f_mean) / f_std, dtype=torch.float64)
        self.m = torch.as_tensor(y.mean(0), dtype=torch.float64)
        self.y = torch.as_tensor(y, dtype=torch.float64) - self.m

    @staticmethod
    def profile_nll(x, y, log_ell, log_s):
        n, dd = y.shape
        k = rbf(x, x, log_ell.exp()) + log_s.exp() * torch.eye(n, dtype=x.dtype)
        chol = torch.linalg.cholesky(k)
        a = torch.linalg.solve_triangular(chol, y, upper=False)
        b = a.T @ a / n
        logdet_k = 2 * torch.log(torch.diagonal(chol)).sum()
        return (0.5 * n * torch.linalg.slogdet(b)[1] + 0.5 * dd * logdet_k) / (n * dd)

    def fit(self, idx, iters=100):
        x, y = self.x[idx], self.y[idx]
        p = torch.zeros(x.shape[1] + 1, dtype=torch.float64)
        p[-1] = np.log(0.1)
        p.requires_grad_(True)
        opt = torch.optim.LBFGS([p], lr=0.5, max_iter=iters, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            loss = self.profile_nll(x, y, p[:-1], p[-1])
            loss.backward()
            return loss

        opt.step(closure)
        q = p.detach()
        self.ell, self.s = q[:-1].exp(), float(q[-1].exp())
        with torch.no_grad():
            self.nll = float(self.profile_nll(x, y, q[:-1], q[-1]))
        return self

    def condition_on_data(self, idx):
        """Training set of the predictions (may be larger than the fit set); B re-estimated on it."""
        self.xt, yt = self.x[idx], self.y[idx]
        k = rbf(self.xt, self.xt, self.ell) + self.s * torch.eye(len(idx), dtype=torch.float64)
        self.chol = torch.linalg.cholesky(k)
        a = torch.linalg.solve_triangular(self.chol, yt, upper=False)
        self.B = a.T @ a / len(idx)
        self.alpha = torch.cholesky_solve(yt, self.chol)
        return self

    def predict(self, x):
        xs = torch.as_tensor((x - self.f_mean) / self.f_std, dtype=torch.float64)
        ks = rbf(xs, self.xt, self.ell)
        v = torch.linalg.solve_triangular(self.chol, ks.T, upper=False)
        c = 1 + self.s - (v * v).sum(0)
        return self.m + ks @ self.alpha, c


def cmd_model(c):
    """Fit (or load) the command GP of this setting; fit set and prediction set drawn from the training windows."""
    parts = [c.load(r) for r in c.s['train']]
    x = np.concatenate([d.features for d in parts])
    y = np.concatenate([d.fut_y.reshape(len(d.t), -1) for d in parts])
    gp = CmdGP(x, y, x.mean(0), x.std(0))
    rng = np.random.default_rng(SEED)
    pred_idx = np.sort(rng.choice(len(x), N_PRED, replace=False))
    fit_idx = pred_idx[np.sort(rng.choice(N_PRED, N_FIT, replace=False))]
    path = c.out / 'cmd_gp.json'
    if path.exists():
        h = json.loads(path.read_text())
        gp.ell, gp.s, gp.nll = torch.tensor(h['ell'], dtype=torch.float64), h['s'], h['nll']
    else:
        t0 = time.time()
        gp.fit(torch.as_tensor(fit_idx))
        h = {'features': FEATURES, 'ell': gp.ell.tolist(), 's': gp.s, 'nll': gp.nll, 'n_fit': N_FIT, 'n_pred': N_PRED,
             'train_windows': int(len(x))}
        path.write_text(json.dumps(h, indent=1))
        print(f'fit in {time.time() - t0:.0f} s', flush=True)
    print('length scales (standardized features):',
          ', '.join(f'{n} {l:.2f}' for n, l in zip(FEATURES, gp.ell.tolist())), f'| s {gp.s:.3f}, NLL/dim {gp.nll:.4f}',
          flush=True)
    return gp.condition_on_data(torch.as_tensor(pred_idx))


def cmd_ticks(gp, d, o, p0, p1, pred=None):
    """Live gyro conditioning of N(mean, c B) at every tick: mean, var (B, TICKS, 3) of the residual."""
    mean, cc = gp.predict(d.features[o]) if pred is None else pred
    cov = cc[:, None, None] * gp.B
    obs = torch.as_tensor(d.fut_y[o].reshape(len(o), -1), dtype=torch.float64)
    means, vars_ = [], []
    for n in range(TICKS):
        r = p0 + p1 * np.repeat(np.arange(1, n + 1), 3)
        m, cv = condition_gaussian(mean, cov, obs[:, :3 * n], r + 1e-12, 3 * (n + A - 1) + np.arange(3))
        means.append(m.numpy())
        vars_.append(torch.diagonal(cv, dim1=1, dim2=2).numpy())
    return np.stack(means, 1), np.stack(vars_, 1)


def cmd_fit_stage(c):
    cmd_model(c)


def cmd_tune_stage(c):
    gp = cmd_model(c)
    for run_name in c.s['val']:
        d = c.load(run_name)
        origins = np.arange(0, len(d.t), c.a.stride)
        sums = {}
        for sl in chunks(len(origins), c.a.chunk):
            o = origins[sl]
            pred = gp.predict(d.features[o])
            y, ph = d.truth[o, A - 1:A - 1 + TICKS], d.phys[o, A - 1:A - 1 + TICKS]
            for p0, p1 in GRID:
                mean, _ = cmd_ticks(gp, d, o, p0, p1, pred)
                sq = (ph + mean - y) ** 2
                sums[(p0, p1)] = sums.get((p0, p1), 0) + np.mean([sq[:, :P].mean(1).sum(-1).sum() for P in PERIODS])
        obj = {k: float(v / len(origins)) for k, v in sums.items()}
        (p0, p1), v = min(obj.items(), key=lambda kv: kv[1])
        best = {'objective': v, 'p0': p0, 'p1': p1}
        out = c.out / f'cmd_tune_{run_name}.json'
        out.write_text(json.dumps({'run': run_name, 'stride': c.a.stride, 'best': best,
                                   'objective': {f'{k[0]}|{k[1]}': v for k, v in obj.items()}}, indent=1))
        print(run_name, best, out, flush=True)


def cmd_eval_stage(c):
    gp = cmd_model(c)
    for run_name, val_name in zip(c.s['test'], c.s['val']):
        b = json.loads((c.out / f'cmd_tune_{val_name}.json').read_text())['best']
        d = c.load(run_name)
        origins = np.arange(0, len(d.t), c.a.stride)
        res = {}
        for sl in chunks(len(origins), c.a.chunk):
            o = origins[sl]
            y, ph = d.truth[o, A - 1:A - 1 + TICKS], d.phys[o, A - 1:A - 1 + TICKS]
            mean, var = cmd_ticks(gp, d, o, b['p0'], b['p1'])
            per = [metrics_gauss(ph[:, n] + mean[:, n], var[:, n], y[:, n]) for n in range(TICKS)]
            for k, v in Acc.periods({k: np.stack([x[k] for x in per], 1) for k in per[0]}).items():
                res.setdefault(f'gpcmd/{k}', []).append(v.astype(np.float32))
        out = {k: np.concatenate(v) for k, v in res.items()}
        path = c.out / f'perorigin_{run_name}_s{c.a.stride}_cmd.npz'
        np.savez_compressed(path, origins=origins, params=json.dumps(b), **out)
        print(run_name, b, 'yaw RMSE 50 / 100 ms:',
              [round(float(np.sqrt(out['gpcmd/sq'][:, i, 2].astype(np.float64).mean()) * 1e3), 1)
               for i in range(len(PERIODS))], path, flush=True)


# ------------------------------------------------------------------ summary

def summary_stage(c):
    """GP vs the methods of the same origins: own physical / MSE rows, and (setting 'all') the flow and Gaussian rows
    of ../gaussian_baseline (perorigin npz of the same runs, stride 1; alignment checked on the physical rows)."""
    rng = np.random.default_rng(SEED)
    summary = {}
    for run_name in c.s['test']:
        z = dict(np.load(c.out / f'perorigin_{run_name}_s1.npz'))
        methods = {m: z for m in ('gp', 'physical', 'mse')}
        since = None
        gb = ROOT / 'runs' / 'gaussian_baseline' / f'perorigin_{run_name}_s1.npz'
        if c.a.setting == 'all' and gb.exists():
            g = dict(np.load(gb))
            assert np.array_equal(g['origins'], z['origins']), 'origins differ from gaussian_baseline'
            assert np.allclose(g['physical/sq'], z['physical/sq'], rtol=1e-5, atol=1e-12), 'truth differs'
            assert np.allclose(g['mse/sq'], z['mse/sq'], rtol=1e-4, atol=1e-10), 'MSE rows differ'
            for m in ('flow16 eq8', 'flow256 eq8', 'flow16 mean', 'gaussA'):
                methods[m] = g
            since = g['info/since_step']
        for suffix, m in (('emp', 'gpemp'), ('cmd', 'gpcmd'), ('hew', 'gphew')):
            ep = c.out / f'perorigin_{run_name}_s1_{suffix}.npz'
            if ep.exists():
                e = dict(np.load(ep))
                assert np.array_equal(e['origins'], z['origins'])
                methods[m] = e
        t = z['t']
        block = np.unique(np.floor((t - t[0]) / BLOCK_S).astype(int), return_inverse=True)[1]
        nb = block.max() + 1
        boot = rng.integers(0, nb, size=(N_BOOT, nb))
        masks = {'all': np.ones(len(t), bool)}
        if since is not None:
            for lo, hi in SINCE_BINS:
                masks[f'since {lo}-{hi}'] = (since >= lo) & (since < hi)
        res = {'origins': int(len(t)), 'blocks': int(nb), 'params': json.loads(str(z['params'])), 'subsets': {}}
        for sname, mask in masks.items():
            cnt = np.bincount(block[mask], minlength=nb).astype(float)
            cb = cnt[boot].sum(1)
            ent = {'n': int(mask.sum()), 'methods': {}, 'diffs': {}}
            for i, P in enumerate(('50ms', '100ms')):
                for m, src in methods.items():
                    sq = src[f'{m}/sq'][mask, i].astype(np.float64)
                    e = ent['methods'].setdefault(m, {})
                    e[P] = {'rmse_yaw': float(np.sqrt(sq[:, 2].mean()) * 1e3),
                            'rmse_axes': (np.sqrt(sq.mean(0)) * 1e3).tolist(),
                            'crps_yaw': float(src[f'{m}/crps'][mask, i, 2].mean() * 1e3),
                            'cover90_yaw': float(np.nanmean(src[f'{m}/cover'][mask, i, 2]))
                            if not np.all(np.isnan(src[f'{m}/cover'][mask, i, 2])) else None}
                refs = [r for r in ('gp', 'gpemp', 'gpcmd', 'gphew') if r in methods]
                for ref in refs:
                    sa = np.bincount(block[mask], weights=methods[ref][f'{ref}/sq'][mask, i, 2].astype(np.float64),
                                     minlength=nb)
                    for m, src in methods.items():
                        if m in refs and refs.index(m) >= refs.index(ref):
                            continue
                        sb = np.bincount(block[mask], weights=src[f'{m}/sq'][mask, i, 2].astype(np.float64), minlength=nb)
                        point = (np.sqrt(sa.sum() / cnt.sum()) - np.sqrt(sb.sum() / cnt.sum())) * 1e3
                        diff = (np.sqrt(sa[boot].sum(1) / cb) - np.sqrt(sb[boot].sum(1) / cb)) * 1e3
                        lo, hi = np.percentile(diff, [2.5, 97.5])
                        ent['diffs'].setdefault(f'{ref} - {m}', {})[P] = [float(point), float(lo), float(hi)]
            res['subsets'][sname] = ent
        summary[run_name] = res
        print(f'\n{run_name} ({res["origins"]} origins, {nb} blocks), yaw, mrad/s')
        for sname, ent in res['subsets'].items():
            print(f'  [{sname}, n {ent["n"]}]')
            for P in ('50ms', '100ms'):
                print(f'    period {P}: ' + ', '.join(f'{m} {v[P]["rmse_yaw"]:.1f}' for m, v in ent['methods'].items()))
                print(f'      ' + ', '.join(f'{k} {v[P][0]:+.1f} [{v[P][1]:+.1f}, {v[P][2]:+.1f}]'
                                            for k, v in ent['diffs'].items()))
    (c.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(c.out / 'summary.json')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('stage', choices=['fit', 'tune', 'eval', 'efit', 'etune', 'eeval', 'cfit', 'ctune', 'ceval', 'summary'])
    p.add_argument('--setting', choices=list(SETTINGS), default='all',
                   help="training data and models: 'all' (as ../gaussian_baseline) or 'floor' (floor-only models)")
    p.add_argument('--stride', type=int)
    p.add_argument('--chunk', type=int, default=4096)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if a.stride is None:
        a.stride = {'tune': 2, 'etune': 2, 'ctune': 2}.get(a.stage, 1)
    c = Ctx(a)
    {'fit': fit_stage, 'tune': tune_stage, 'eval': eval_stage, 'efit': emp_fit_stage, 'etune': emp_tune_stage,
     'eeval': emp_eval_stage, 'cfit': cmd_fit_stage, 'ctune': cmd_tune_stage, 'ceval': cmd_eval_stage,
     'summary': summary_stage}[a.stage](c)


if __name__ == '__main__':
    main()
