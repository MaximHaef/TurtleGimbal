#!/usr/bin/env python3
"""Example of ../multimodality/fig_multimodal_example.png (floor s5, t = 403.84 s) with the Gaussian baselines added.

    python3 paper_experiments/gaussian_baseline/fig_example.py [--run gimbal_floor_s5 --t 403.84]

Panel (a), at t_k: the 16 flow candidates and the MSE U-Net as in the original, plus the ±2σ band of Gaussian B
(its mean is the MSE prediction). Panel (b), after n = 4 gyro samples: eq. 8 as in the original, plus the
conditioned mean of Gaussian B with its ±2σ band (diagonal of Σ_f|y) and the conditioned mean of Gaussian A.
The 16 candidates and their eq. 8 weights are those of the original figure (cache of find_examples.py, p0, p1 of
../model_comparison); Gaussian A is fitted to the 256 candidates of this experiment's cache (another noise draw);
the Gaussians use their own p0, p1 (and λ) tuned on s4. Needs runs/, data/ and both caches.
Writes fig_gaussian_vs_flow_example.{pdf,png}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_conditioning as ec  # noqa: E402
from find_examples import C_FLOW, C_GRAY, YAW, Data, draw, tuned_p  # noqa: E402
from gaussian_head import GaussianPredictor, condition_gaussian, gyro_noise_diag  # noqa: E402
from gimbal_control.proposal_weighting import log_weight_history  # noqa: E402
from replay_weighting import deterministic, rest_gyro_variance  # noqa: E402
from dataset import find_runs, load_mounting, load_run, mounting_for  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402

C_GAUSS = '#f47230'


def conditioned(mu, cov, truth, n, sigma2, p, lam=0.0):
    """Mean and sd of yaw over steps 1..F after n gyro samples."""
    cov = ec.shrink(cov[None], lam)[0] if lam else cov
    F = len(mu) // 3
    q = np.arange(F) * 3 + YAW
    m, c = condition_gaussian(torch.as_tensor(mu[None]), torch.as_tensor(cov[None]),
                              torch.as_tensor(truth[:n].reshape(1, -1)), gyro_noise_diag(n, sigma2, p['p0'], p['p1']), q)
    return m[0].numpy(), np.sqrt(np.clip(torch.diagonal(c[0]).numpy(), 0, None))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', default='gimbal_floor_s5')
    p.add_argument('--t', type=float, default=403.84)
    p.add_argument('--gauss', help='variant B checkpoint (default: the one summary.json uses)')
    a = p.parse_args()
    P, A = 5, 5
    summary = json.loads((ROOT / 'runs/gaussian_baseline/summary.json').read_text())
    gname = summary['gaussB_primary']
    gpath = a.gauss or str(ROOT / 'runs' / f"gauss_{gname.split('_')[1]}_all" / 'best.pt')
    gauss, _, _ = GaussianPredictor.load(gpath)
    flow, cfg, ck = load_checkpoint(ROOT / 'runs/unet_m_all/best.pt', torch.device('cpu'))
    det_model, _, _ = load_checkpoint(ROOT / 'runs/unet_mse_all/best.pt', torch.device('cpu'))
    d_dir = find_runs([ROOT / 'data/no_paper', ROOT / 'bags'], [a.run])[0]
    run = load_run(d_dir, mounting_for(load_mounting(ROOT / 'tools/flow_predictor/imu_a_mountings.yaml'), d_dir.name))
    d, sigma2 = Data(run, cfg), rest_gyro_variance(run)

    # origin and candidates of the original figure (find_examples.py cache, stride 2, M = 16)
    fe = np.load(ROOT / 'paper_experiments/multimodality/cache' / f'{a.run}_M16_N4_s2.npz')
    origins2 = np.arange(0, len(d.t), 2)
    k = int(np.argmin(np.abs(d.t[origins2] - d.t[0] - a.t)))
    o = origins2[k]
    props = fe['props'][k].astype(np.float64)
    p0, p1 = tuned_p(16, a.run)
    hist = log_weight_history(props, d.truth[o, :P], sigma2, p0, p1)
    det = deterministic(det_model, d.context[o:o + 1])[0].astype(np.float64)
    det_traj = d.phys[o] + det
    truth = d.truth[o]

    # Gaussian B and A over the horizon, step-major (F * 3)
    with torch.no_grad():
        res_b, cov_b = gauss.predict(d.context[o:o + 1])
    mu_b, cov_b = (d.phys[o] + res_b[0].double().numpy()).reshape(-1), cov_b[0].double().numpy()
    big = np.load(ec.cache_path(a.run, 1), mmap_mode='r')[o].astype(np.float64)        # stride-1 cache: index = window
    mu_a, cov_a = (v[0] for v in ec.fit_gauss(big[None]))
    pa, pb = ec.tuned(a.run, 'gaussA'), ec.tuned(a.run, gname)
    F = cfg.horizon
    tf = np.arange(1, F + 1) * 10
    n = P - 1
    b0_m, b0_s = conditioned(mu_b, cov_b, truth, 0, sigma2, pb)
    bn_m, bn_s = conditioned(mu_b, cov_b, truth, n, sigma2, pb)
    an_m, _ = conditioned(mu_a, cov_a, truth, n, sigma2, pa, pa['lambda'])
    w = np.exp(hist[n])
    eq8 = (w[:, None] * props[:, :, YAW]).sum(0)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': C_GRAY, 'xtick.color': C_GRAY, 'ytick.color': C_GRAY})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    draw(axes[0], d, d.run, o, props, det_traj, hist, 0, P, '(a) at t_k: no gyro sample yet', False)
    axes[0].fill_between(tf, b0_m - 2 * b0_s, b0_m + 2 * b0_s, color=C_GAUSS, alpha=0.18, lw=0, zorder=1,
                         label='Gaussian B, ±2σ')
    draw(axes[1], d, d.run, o, props, det_traj, hist, n, P, f'(b) at t_k + {n * 10} ms: conditioned on the gyro', True)
    axes[1].fill_between(tf, bn_m - 2 * bn_s, bn_m + 2 * bn_s, color=C_GAUSS, alpha=0.18, lw=0, zorder=1)
    axes[1].plot(tf, bn_m, color=C_GAUSS, lw=2.0, label='Gaussian B, conditioned mean', zorder=5)
    axes[1].plot(tf, an_m, color=C_GAUSS, lw=1.4, ls=(0, (3, 1.5)), label='Gaussian A, conditioned mean', zorder=5)
    axes[0].set_ylabel('yaw rate ω_z (rad/s)')
    for ax in axes:
        ax.set_xlim(-150, 200)
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc='lower center', ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'fig_gaussian_vs_flow_example.{ext}', dpi=200)

    # numbers for the caption: yaw at selected steps, and the replay error over this period
    print(f'{a.run} t = {d.t[o] - d.t[0]:.2f} s (origin {o}); eq. 8 p0 {p0:g} p1 {p1:g}; Gaussian A {pa}; {gname} {pb}')
    print(f'{"step ms":>8s} {"truth":>7s} {"MSE":>7s} {"eq.8":>7s} {"mean16":>7s} {"B cond":>7s} {"B sd":>6s} {"A cond":>7s}')
    for j in range(F):
        print(f'{tf[j]:8.0f} {truth[j, YAW]:7.3f} {det_traj[j, YAW]:7.3f} {eq8[j]:7.3f} {props[:, j, YAW].mean():7.3f} '
              f'{bn_m[j]:7.3f} {bn_s[j]:6.3f} {an_m[j]:7.3f}')
    err = {k_: 0.0 for k_ in ('MSE', 'plain mean', 'eq. 8', 'Gaussian A', 'Gaussian B')}
    for t in range(P):
        i = t + A - 1
        wt = np.exp(hist[t])
        y = truth[i, YAW]
        err['MSE'] += (det_traj[i, YAW] - y) ** 2 / P
        err['plain mean'] += (props[:, i, YAW].mean() - y) ** 2 / P
        err['eq. 8'] += ((wt * props[:, i, YAW]).sum() - y) ** 2 / P
        err['Gaussian A'] += (conditioned(mu_a, cov_a, truth, t, sigma2, pa, pa['lambda'])[0][i] - y) ** 2 / P
        err['Gaussian B'] += (conditioned(mu_b, cov_b, truth, t, sigma2, pb)[0][i] - y) ** 2 / P
    print('yaw RMSE over this period (mrad/s): ' + ', '.join(f'{k_} {1e3 * np.sqrt(v):.0f}' for k_, v in err.items()))
    print(HERE / 'fig_gaussian_vs_flow_example.png')


if __name__ == '__main__':
    main()
