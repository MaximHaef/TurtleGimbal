#!/usr/bin/env python3
"""GP residual dynamics as in Hewing, Kabzan, Zeilinger, "Cautious Model Predictive Control Using Gaussian Process
Regression", IEEE TCST 28(6), 2020 (Secs. II-C, III-A), in the replay timing of ../gaussian_baseline (same origins,
ticks, metrics and eq. 8 gyro conditioning as eval_gp.py).

    python3 paper_experiments/gp_baseline/eval_hewing.py fit      # hyperparameters per variant (marginal likelihood)
    python3 paper_experiments/gp_baseline/eval_hewing.py tune     # variant, (p0, p1) on s4 (stride 2), per terrain
    python3 paper_experiments/gp_baseline/eval_hewing.py eval     # s5, stride 1 -> perorigin_<run>_s1_hew.npz
then eval_gp.py summary (picks up the 'gphew' rows).

Model (paper eq. 1, B_d selects the angular velocity):
    x = (omega (3), v),  u = (v_cmd, w_cmd)
    omega(k+1) = f_omega(x, u) + d(z) + w,   v(k+1) = f_v(x, u)
f is eq. (6) over one step dt = 10 ms (first-order lags; f_omega_x = f_omega_y = 0 as in the planar model),
d one GP per axis (paper eq. 2) with the squared-exponential ARD kernel (eq. 3), zero prior mean, sigma_f, ell and the
noise variance sigma_n^2 = Sigma_w by maximum likelihood. GP input z = (omega, v, u) and, per variant, the command at
past lags (the paper extends the state by previous inputs; here only as GP inputs).
Training transitions: a 10 ms grid over the valid windows of the training runs (gyro interpolated, odometry and
command held), N points drawn at random, exact GP (the paper uses an exact GP for accuracy and FITC only for speed).
Prediction: rollout over F steps from x0 = (newest IMU A sample, odometry v), command u_k held (lagged commands from
the history while they lie before t_k), mean and covariance by the first-order Taylor propagation of eq. (8):
    mu_{i+1} = f(mu_i, u) + mu_d(mu_i, u),   Sigma_{i+1} = A_i Sigma_i A_i^T + Sigma_d(mu_i, u) + Sigma_w,
with A_i the Jacobian of f + mu_d w.r.t. omega (v is deterministic). The cross-covariances between steps follow from
the same linearization (Cov(x_{i+1}, x_l) = A_i Cov(x_i, x_l)), which gives the joint Gaussian over the 60 horizon
values that the eq. 8 gyro conditioning needs (as eval_gp.py cmd_ticks). With the ML length scales the Jacobian
has singular values up to ~10 at some origins, the linearized covariance then grows by orders of magnitude over the
horizon and the conditioning amplifies the innovation; tune therefore also scores the open-loop prediction
(p0 = 'open': rollout mean and propagated variance, as the paper predicts), and the best of all on s4 is used.
"""
import argparse
import json
import time

import numpy as np
import torch

from eval_gp import GRID, ROOT, SEED, SETTINGS, chunks
from eval_gp import Ctx as GpCtx
from eval_conditioning import A, PERIODS, TICKS, Acc, metrics_gauss
from dataset import _interp, find_runs, load_run, make_windows, mounting_for, unique_stamps  # noqa: E402
from gaussian_head import condition_gaussian  # noqa: E402

AXES = ('wx', 'wy', 'wz')
# variants: (name, command lags [s], N training points)
VARIANTS = [('lag0_n2000', (), 2000),
            ('lag40_80_n2000', (0.04, 0.08), 2000),
            ('lag40_80_160_n2000', (0.04, 0.08, 0.16), 2000),
            ('lag40_80_n4000', (0.04, 0.08), 4000)]
VARIANT = {v[0]: v for v in VARIANTS}


def zoh(t_src, x_src, tq):
    """Value held from the newest sample at or before tq (first sample before the start)."""
    return x_src[np.clip(np.searchsorted(t_src, tq, side='right') - 1, 0, None)]


def inputs(omega, v, u, lag_cmds):
    """GP input z (B, 6 + 2 * lags): omega (3), v, v_cmd, w_cmd, lagged (v_cmd, w_cmd)."""
    return np.concatenate([omega, v[:, None], u] + list(lag_cmds), 1)


class Ctx(GpCtx):
    def windows(self, run_name):
        d_dir = find_runs([ROOT / 'data/no_paper', ROOT / 'bags'], [run_name])[0]
        run = load_run(d_dir, mounting_for(self.mounting, d_dir.name))
        return run, make_windows(run, self.cfg)

    def transitions(self, run_name, lags):
        """10 ms transitions over the valid windows: z (n, dz), y (n, 3) = omega(t + dt) - f_omega(x(t), u(t))."""
        run, w = self.windows(run_name)
        cfg = self.cfg
        dt = cfg.dt
        t = np.unique(np.concatenate([w['t'] + j * dt for j in range(2)]))      # 100 Hz, inside valid windows
        it, g = unique_stamps(run['imu_t'], run['gyro'])
        om0, om1 = _interp(t, it, g), _interp(t + dt, it, g)
        v = zoh(run['odom_t'], run['odom_v'], t)
        u = zoh(run['cmd_t'], run['u'], t)
        lag_cmds = [zoh(run['cmd_t'], run['u'], t - l) for l in lags]
        y = om1.copy()                                          # f_omega_x = f_omega_y = 0
        y[:, 2] -= u[:, 1] + (om0[:, 2] - u[:, 1]) * np.exp(-dt / cfg.tau_omega)
        return inputs(om0, v, u, lag_cmds), y

    def test_windows(self, run_name, lags):
        """Per window: x0, u_k, the lagged commands at every rollout step, truth, phys (as Data / eval_gp)."""
        run, w = self.windows(run_name)
        F, dt = self.cfg.horizon, self.cfg.dt
        i_last = np.searchsorted(run['imu_t'], w['t'], side='right') - 1
        lag = [np.stack([zoh(run['cmd_t'], run['u'], np.minimum(w['t'] + i * dt - l, w['t'])) for i in range(F)], 1)
               for l in lags]                                                     # each (B, F, 2)
        return {'t': w['t'], 'omega0': run['gyro'][i_last], 'v0': w['v'], 'u': w['u_hist'][:, -1], 'lag': lag,
                'truth': w['target'], 'phys': w['phys']}


# ------------------------------------------------------------------ GP

def se(za, zb, ell, sf2):
    a, b = za / ell, zb / ell
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return sf2 * torch.exp(-0.5 * d2.clamp_min(0))


def fit_axis(z, y, iters=150):
    """ML hyperparameters of one output: log ell (dz), log sf2, log sn2; zero prior mean."""
    z, y = torch.as_tensor(z), torch.as_tensor(y)
    n = len(y)
    vy = float(y.var())
    p = torch.cat([torch.log(z.std(0)), torch.tensor([np.log(0.5 * vy), np.log(0.5 * vy)], dtype=torch.float64)])
    p.requires_grad_(True)
    eye = torch.eye(n, dtype=torch.float64)

    def nll():
        k = se(z, z, p[:-2].exp(), p[-2].exp()) + p[-1].exp() * eye
        chol = torch.linalg.cholesky(k)
        a = torch.cholesky_solve(y[:, None], chol)
        return (0.5 * (y[:, None] * a).sum() + torch.log(torch.diagonal(chol)).sum()) / n + 0.5 * np.log(2 * np.pi)

    opt = torch.optim.LBFGS([p], lr=0.5, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        loss = float(nll())
    q = p.detach()
    return {'ell': q[:-2].exp().tolist(), 'sf2': float(q[-2].exp()), 'sn2': float(q[-1].exp()), 'nll': loss}


class ResidualGP:
    """Three independent exact GPs on the same training inputs (paper eqs. 2, 4)."""

    def __init__(self, z, y, hps):
        self.z = torch.as_tensor(z)
        self.hp = [{'ell': torch.tensor(h['ell'], dtype=torch.float64), 'sf2': h['sf2'], 'sn2': h['sn2']} for h in hps]
        self.alpha, self.kinv = [], []
        eye = torch.eye(len(z), dtype=torch.float64)
        for a, h in enumerate(self.hp):
            k = se(self.z, self.z, h['ell'], h['sf2']) + h['sn2'] * eye
            chol = torch.linalg.cholesky(k)
            self.alpha.append(torch.cholesky_solve(torch.as_tensor(y[:, a:a + 1]), chol)[:, 0])
            self.kinv.append(torch.cholesky_inverse(chol))

    def __call__(self, zq):
        """Mean (B, 3), latent variance (B, 3), d mean / d z (B, 3, dz) at zq (B, dz)."""
        means, vars_, grads = [], [], []
        for h, alpha, kinv in zip(self.hp, self.alpha, self.kinv):
            ks = se(zq, self.z, h['ell'], h['sf2'])                         # (B, N)
            means.append(ks @ alpha)
            vars_.append((h['sf2'] - ((ks @ kinv) * ks).sum(1)).clamp_min(0))
            wgt = ks * alpha                                                   # (B, N)
            grads.append(-(wgt.sum(1, keepdim=True) * zq - wgt @ self.z) / h['ell'] ** 2)
        return torch.stack(means, 1), torch.stack(vars_, 1), torch.stack(grads, 1)


def rollout(gp, tw, o, cfg):
    """Eq. (8) with cross-covariances: mean (B, 3F) and covariance (B, 3F, 3F) of omega at steps 1..F, step-major."""
    F, dt = cfg.horizon, cfg.dt
    ew, ev = np.exp(-dt / cfg.tau_omega), np.exp(-dt / cfg.tau_v)
    om = torch.as_tensor(tw['omega0'][o])
    v = torch.as_tensor(tw['v0'][o])
    u = torch.as_tensor(tw['u'][o])
    B = len(o)
    sn2 = torch.tensor([h['sn2'] for h in gp.hp], dtype=torch.float64)
    means = []
    cov = torch.zeros(B, 3 * F, 3 * F, dtype=torch.float64)
    for i in range(F):
        lag = [torch.as_tensor(L[o, i]) for L in tw['lag']]
        z = torch.cat([om, v[:, None], u] + lag, 1)
        md, vd, gd = gp(z)
        f = torch.zeros_like(om)
        f[:, 2] = u[:, 1] + (om[:, 2] - u[:, 1]) * ew
        jac = gd[:, :, :3].clone()                                             # d (f + mu_d) / d omega
        jac[:, 2, 2] += ew
        s = slice(3 * i, 3 * i + 3)
        if i == 0:
            cov[:, s, s] = torch.diag_embed(vd + sn2)                         # Sigma_0 = 0 (x0 measured)
        else:
            p = slice(3 * (i - 1), 3 * i)
            cross = jac @ cov[:, p, :3 * i]                                    # Cov(x_{i+1}, x_l), l = 1..i
            cov[:, s, :3 * i] = cross
            cov[:, :3 * i, s] = cross.transpose(1, 2)
            cov[:, s, s] = jac @ cov[:, p, p] @ jac.transpose(1, 2) + torch.diag_embed(vd + sn2)
        om = f + md
        v = u[:, 0] + (v - u[:, 0]) * ev
        means.append(om)
    return torch.cat(means, 1), cov


def gyro_ticks(mean, cov, truth, p0, p1):
    """Eq. 8 timing: per tick n condition on the gyro at steps 1..n, query step n + a. mean, var (B, TICKS, 3).
    p0 = 'open': no conditioning, the rollout mean and marginal variance of step n + a (the paper's prediction)."""
    if p0 == 'open':
        B = len(mean)
        q = slice(3 * (A - 1), 3 * (A - 1 + TICKS))
        return (mean[:, q].numpy().reshape(B, TICKS, 3),
                torch.diagonal(cov, dim1=1, dim2=2)[:, q].numpy().reshape(B, TICKS, 3))
    obs = torch.as_tensor(truth.reshape(len(truth), -1))
    ms, vs = [], []
    for n in range(TICKS):
        r = p0 + p1 * np.repeat(np.arange(1, n + 1), 3)
        m, cv = condition_gaussian(mean, cov, obs[:, :3 * n], r + 1e-12, 3 * (n + A - 1) + np.arange(3))
        ms.append(m.numpy())
        vs.append(torch.diagonal(cv, dim1=1, dim2=2).numpy())
    return np.stack(ms, 1), np.stack(vs, 1)


# ------------------------------------------------------------------ stages

def training_set(c, lags, n):
    parts = [c.transitions(r, lags) for r in c.s['train']]
    z, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    idx = np.sort(np.random.default_rng(SEED).choice(len(z), n, replace=False))
    return z[idx], y[idx], len(z)


def model(c, name):
    _, lags, n = VARIANT[name]
    z, y, _ = training_set(c, lags, n)
    hp = json.loads((c.out / 'hewing_hp.json').read_text())[name]
    return ResidualGP(z, y, hp['axes'])


def fit_stage(c):
    path = c.out / 'hewing_hp.json'
    out = json.loads(path.read_text()) if path.exists() else {}
    for name, lags, n in VARIANTS:
        if c.a.variant and name not in c.a.variant:
            continue
        z, y, total = training_set(c, lags, n)
        t0, axes = time.time(), []
        for a, ax in enumerate(AXES):
            h = fit_axis(z, y[:, a])
            axes.append(h)
            print(f'{name} {ax}: sigma_f {np.sqrt(h["sf2"]) * 1e3:.1f}, sigma_n {np.sqrt(h["sn2"]) * 1e3:.1f} mrad/s, '
                  f'ell {[round(l, 3) for l in h["ell"]]}, NLL {h["nll"]:.3f}', flush=True)
        out[name] = {'lags': list(lags), 'n': n, 'transitions': int(total), 'axes': axes,
                     'inputs': ['wx', 'wy', 'wz', 'v', 'v_cmd', 'w_cmd'] + [f'{q}(-{l * 1e3:.0f}ms)' for l in lags
                                                                          for q in ('v_cmd', 'w_cmd')]}
        path.write_text(json.dumps(out, indent=1))
        print(f'{name}: {time.time() - t0:.0f} s', flush=True)
    print(path)


def tune_stage(c):
    for run_name in c.s['val']:
        obj, t0 = {}, time.time()
        for name, lags, _ in VARIANTS:
            if c.a.variant and name not in c.a.variant:
                continue
            gp = model(c, name)
            tw = c.test_windows(run_name, lags)
            origins = np.arange(0, len(tw['t']), c.a.stride)
            sums, open_loop = {}, 0.0
            for sl in chunks(len(origins), c.a.chunk):
                o = origins[sl]
                mean, cov = rollout(gp, tw, o, c.cfg)
                y = tw['truth'][o, A - 1:A - 1 + TICKS]
                open_loop += float(((mean.numpy().reshape(len(o), -1, 3)[:, A - 1, 2] - y[:, 0, 2]) ** 2).sum())
                for p0, p1 in [('open', 0.0)] + GRID:
                    m, _ = gyro_ticks(mean, cov, tw['truth'][o], p0, p1)
                    sq = (m - y) ** 2
                    sums[(p0, p1)] = sums.get((p0, p1), 0) + np.mean([sq[:, :P].mean(1).sum(-1).sum() for P in PERIODS])
            for k, v in sums.items():
                obj[(name, *k)] = float(v / len(origins))
            best_pp = min((k for k in sums if k[0] != 'open'), key=sums.get)
            print(f'{run_name} {name}: open-loop objective {sums[("open", 0.0)] / len(origins):.3e}', flush=True)
            print(f'{run_name} {name}: yaw RMSE at step a without gyro conditioning '
                  f'{np.sqrt(open_loop / len(origins)) * 1e3:.1f} mrad/s; best (p0, p1) {best_pp}, objective '
                  f'{obj[(name, *best_pp)]:.3e} ({time.time() - t0:.0f} s)', flush=True)
        out = c.out / f'hewing_tune_{run_name}.json'
        table = json.loads(out.read_text())['objective'] if out.exists() else {}      # keeps other variants' rows
        table.update({f'{k[0]}|{k[1]}|{k[2]}': val for k, val in obj.items()})
        key, v = min(table.items(), key=lambda kv: kv[1])
        name, p0, p1 = key.split('|')
        best = {'objective': v, 'variant': name, 'p0': p0 if p0 == 'open' else float(p0), 'p1': float(p1)}
        out.write_text(json.dumps({'run': run_name, 'stride': c.a.stride, 'best': best, 'objective': table}, indent=1))
        print(run_name, best, out, flush=True)


def eval_stage(c):
    for run_name, val_name in zip(c.s['test'], c.s['val']):
        b = json.loads((c.out / f'hewing_tune_{val_name}.json').read_text())['best']
        gp = model(c, b['variant'])
        tw = c.test_windows(run_name, VARIANT[b['variant']][1])
        origins = np.arange(0, len(tw['t']), c.a.stride)
        res, t0 = {}, time.time()
        for sl in chunks(len(origins), c.a.chunk):
            o = origins[sl]
            mean, cov = rollout(gp, tw, o, c.cfg)
            m, var = gyro_ticks(mean, cov, tw['truth'][o], b['p0'], b['p1'])
            y = tw['truth'][o, A - 1:A - 1 + TICKS]
            per = [metrics_gauss(m[:, n], var[:, n], y[:, n]) for n in range(TICKS)]
            for k, v in Acc.periods({k: np.stack([x[k] for x in per], 1) for k in per[0]}).items():
                res.setdefault(f'gphew/{k}', []).append(v.astype(np.float32))
            print(f'{run_name}: {sl.stop}/{len(origins)} origins, {time.time() - t0:.0f} s', flush=True)
        out = {k: np.concatenate(v) for k, v in res.items()}
        path = c.out / f'perorigin_{run_name}_s{c.a.stride}_hew.npz'
        np.savez_compressed(path, origins=origins, params=json.dumps(b), **out)
        print(run_name, b, 'yaw RMSE 50 / 100 ms:',
              [round(float(np.sqrt(out['gphew/sq'][:, i, 2].astype(np.float64).mean()) * 1e3), 1)
               for i in range(len(PERIODS))], path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('stage', choices=['fit', 'tune', 'eval'])
    p.add_argument('--setting', choices=list(SETTINGS), default='all')
    p.add_argument('--variant', nargs='*', help='only these variants (fit, tune)')
    p.add_argument('--stride', type=int)
    p.add_argument('--chunk', type=int, default=1024)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if a.stride is None:
        a.stride = 2 if a.stage == 'tune' else 1
    c = Ctx(a)
    {'fit': fit_stage, 'tune': tune_stage, 'eval': eval_stage}[a.stage](c)


if __name__ == '__main__':
    main()
