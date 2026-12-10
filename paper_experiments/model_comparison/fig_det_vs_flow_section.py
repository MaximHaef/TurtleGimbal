#!/usr/bin/env python3
"""Figure: deterministic U-Net L vs flow U-Net S + eq. 8 (M = 8) over a section of a test run, in the replay timing.

    python3 paper_experiments/model_comparison/fig_det_vs_flow_section.py                 # best section of both runs
    python3 paper_experiments/model_comparison/fig_det_vs_flow_section.py --run gimbal_floor_s5 --start 403.2

The origins t_k of the data are the /base_command messages (every 20 ms). The predictor runs at the origins nearest to
a 50 ms grid (t_k 40 or 60 ms apart). At each 10 ms controller tick tau the controller uses the newest prediction:
n = (tau - t_k) / dt gyro samples after t_k it needs the yaw rate at tau + T_a (step n + a of the horizon, a = 5):
the deterministic network's prediction from t_k (held), and the eq. 8 weighted mean of the M = 8 flow candidates of
t_k after the n gyro samples measured since t_k. Plotted over the time they predict, against the IMU A gyro then.

Section choice (without --start): the --length window with the largest sum over its origins of (squared error of the
deterministic U-Net - squared error of flow + eq. 8), each origin taken as t_k with the replay errors of
eval_stride1.py (period 50 ms; runs/model_comparison_s1/perorigin_<run>.npz). It is the section where the flow gains
most, not a typical one; the run-wide numbers are in ../comparison_table.tex.
The candidates are drawn again with the same seeded noise batches as eval_stride1.py; the replay errors of the shown
origins (ticks n = 0 .. 4) must equal the stored ones (checked).

Writes fig_det_vs_flow_section.{pdf,png} to this folder. Needs runs/ and data/ (not in Git).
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
import eval_stride1 as es  # noqa: E402
from eval_stride1 import ec  # noqa: E402

A, P, M, YAW, DT = ec.A, 5, 8, 2, 0.01      # P: ticks of the stored replay errors (period 50 ms)
PERIOD = 0.05                                # predictor period of the figure (s)
METHOD = f'unet_s flow{M} eq8'
C_MSE, C_FLOW, C_TRUTH, C_GRAY = '#00b894', '#257de0', '#1f1f1f', '#8a8a8a'   # as ../multimodality


def best_section(run_name, t, length):
    """(summed squared-error gain of flow over det, start origin) of the best window of the given length."""
    z = np.load(es.OUT / f'perorigin_{run_name}.npz')
    gain = (z['mse/sq'][:, 0, YAW] - z[f'{METHOD}/sq'][:, 0, YAW]).astype(np.float64)   # per origin as t_k
    c = np.concatenate([[0], np.cumsum(gain)])
    end = np.searchsorted(t, t + length, side='left')                # first origin after each window
    s = c[end] - c[np.arange(len(t))]
    s[t + length > t[-1]] = -np.inf
    j = int(np.argmax(s))
    return float(s[j]), j


def candidates(c, d, origins):
    """Flow candidates (len(origins), M, F, 3) with the noise of eval_stride1.sample (batches of c.a.batch origins)."""
    F, out = c.cfg.horizon, {}
    n_all = len(d.t)
    for b0 in sorted({int(o) // c.a.batch * c.a.batch for o in origins}):
        o = np.arange(b0, min(b0 + c.a.batch, n_all))
        gen = torch.Generator().manual_seed(es.SEED * 1_000_003 + b0)
        noise = torch.randn((len(o), es.M_MAX, F, 3), generator=gen)
        with torch.no_grad():
            res = c.flow.sample(d.context[o], es.M_MAX, es.N_STEPS, noise=noise).numpy()
        x = (d.phys[o][:, None] + res).astype(np.float32)
        out.update({int(oo): x[i, :M] for i, oo in enumerate(o)})
    return np.stack([out[int(o)] for o in origins]).astype(np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', choices=ec.TEST, help='default: the run with the larger gain')
    p.add_argument('--start', type=float, help='section start in s after the first window (default: best section)')
    p.add_argument('--length', type=float, default=2.0, help='section length in s')
    p.add_argument('--pad', type=float, default=0.3, help='s shown before the found section (lead-in to its first step)')
    p.add_argument('--flow', default=str(ROOT / 'runs/unet_s_all/best.pt'))
    p.add_argument('--det', default=str(ROOT / 'runs/unet_mse_all/best.pt'))
    p.add_argument('--lstm', default=str(ROOT / 'runs/lstm_all/best.pt'))
    p.add_argument('--data', nargs='+', default=[str(ROOT / 'data/no_paper'), str(ROOT / 'bags')])
    p.add_argument('--mounting', default=str(ROOT / 'tools/flow_predictor/imu_a_mountings.yaml'))
    p.add_argument('--out', default=str(HERE / 'fig_det_vs_flow_section'))
    a = p.parse_args()
    a.batch, a.threads = 64, 4                                     # as eval_stride1.py (the noise depends on batch)

    runs = [a.run] if a.run else ec.TEST
    c = es.Ctx(a)
    data = {r: c.load(r, 1) for r in runs}
    if a.start is None:
        found = {r: best_section(r, data[r][0].t, a.length) for r in runs}
        run_name = max(found, key=lambda r: found[r][0])
        o0 = found[run_name][1]
    else:
        run_name = runs[0]
    d, _, sigma2 = data[run_name]
    t_rel = d.t - d.t[0]
    if a.start is not None:
        o0 = int(np.argmin(np.abs(t_rel - a.start)))
    else:
        o0 = int(np.argmin(np.abs(d.t - (d.t[o0] - a.pad))))
        a.length += a.pad
    grid = d.t[o0] + PERIOD * np.arange(int(round(a.length / PERIOD)) + 1)
    hi = np.clip(np.searchsorted(d.t, grid), 1, len(d.t) - 1)
    tk = np.unique(np.where(np.abs(d.t[hi] - grid) < np.abs(d.t[hi - 1] - grid), hi, hi - 1))   # nearest origins
    p8 = json.loads((es.OUT / f'tune_{ec.VAL_OF[run_name]}.json').read_text())['best'][METHOD]
    nmax = int(round(np.max(np.diff(d.t[tk])) / DT))                  # ticks until the next prediction
    assert nmax <= 9, f'predictor gap of {nmax} ticks'

    x = candidates(c, d, tk)                                        # (K, M, F, 3)
    det = es.deterministic(c.det, d.context[tk])                    # (K, F, 3) residuals
    hist = np.exp(ec.log_weight_history(x, d.truth[tk, :nmax], sigma2, p8['p0'], p8['p1']))   # (K, nmax + 1, M)
    q = A - 1 + np.arange(nmax + 1)                                 # horizon index of step n + a
    truth_k = d.truth[tk][:, q, YAW]
    det_k = (d.phys[tk] + det)[:, q, YAW]
    flow_k = np.einsum('knm,kmn->kn', hist, x[:, :, q, YAW])
    # the replay errors of these origins (ticks 0 .. P - 1) must equal eval_stride1.py's
    z = np.load(es.OUT / f'perorigin_{run_name}.npz')
    assert np.allclose(((flow_k - truth_k)[:, :P] ** 2).mean(1), z[f'{METHOD}/sq'][tk, 0, YAW], rtol=1e-4, atol=1e-9)
    assert np.allclose(((det_k - truth_k)[:, :P] ** 2).mean(1), z['mse/sq'][tk, 0, YAW], rtol=1e-4, atol=1e-9)
    # controller ticks: 10 ms grid from the first to the last t_k; each uses the newest prediction
    tau = d.t[tk[0]] + DT * np.arange(int(round((d.t[tk[-1]] - d.t[tk[0]]) / DT)))
    k = np.searchsorted(d.t[tk], tau + 1e-6, side='right') - 1
    n = np.round((tau - d.t[tk][k]) / DT).astype(int)
    t_pred = tau + A * DT - d.t[o0]                                 # time of the predicted value, s from section start
    truth, y_det, y_flow = truth_k[k, n], det_k[k, n], flow_k[k, n]

    t, tr, yd, yf = t_pred, truth, y_det, y_flow
    rmse = lambda e: np.sqrt(np.mean(e ** 2)) * 1e3                 # noqa: E731
    r_det, r_flow = rmse(yd - tr), rmse(yf - tr)
    run_all = {m: np.sqrt(z[f'{m}/sq'][:, 0, YAW].mean()) * 1e3 for m in ('mse', METHOD)}
    ct, cu = d.run['cmd_t'], d.run['u'][:, 1]
    t_sec0 = d.t[o0]
    cm = (ct >= t_sec0 - 0.2) & (ct <= t_sec0 + t[-1] + 0.05)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': C_GRAY, 'xtick.color': C_GRAY, 'ytick.color': C_GRAY,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, (ax, ae) = plt.subplots(2, 1, figsize=(3.5, 3.3), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]})
    ax.step(ct[cm] - t_sec0, cu[cm], where='post', color=C_GRAY, lw=1.0, label='command')
    ax.plot(t, tr, color=C_TRUTH, lw=1.3, label='IMU gyro (measured)', zorder=5)
    ax.plot(t, yd, color=C_MSE, lw=1.3, label='U-Net L, deterministic', zorder=3)
    ax.plot(t, yf, color=C_FLOW, lw=1.3, label=f'flow U-Net S + eq. 8, $M={M}$', zorder=4)
    ax.set_ylabel('yaw rate (rad/s)')
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, fontsize=6.5,
               handlelength=1.6, columnspacing=1.2)
    ae.plot(t, np.abs(yd - tr), color=C_MSE, lw=1.0, label=f'deterministic, RMSE {r_det:.0f} mrad/s')
    ae.plot(t, np.abs(yf - tr), color=C_FLOW, lw=1.0, label=f'flow + eq. 8, RMSE {r_flow:.0f} mrad/s')
    ae.set_ylabel('|error| (rad/s)')
    ae.set_xlabel('time (s)')
    ae.set_ylim(bottom=0)
    ae.legend(loc='upper right', frameon=False, fontsize=6.5, handlelength=1.6)
    ax.set_xlim(t[0], t[-1])
    fig.align_ylabels((ax, ae))
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.9))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=300)
    # data for the pgfplots version (fig_det_vs_flow_section.tex): time in s from the section start, rad/s
    np.savetxt(f'{a.out}.csv', np.column_stack([t, tr, yd, yf, np.abs(yd - tr), np.abs(yf - tr)]), fmt='%.4f',
               delimiter=',', header='t,gyro,det,flow,err_det,err_flow', comments='')
    j0 = np.searchsorted(ct, t_sec0 + t[0], side='right') - 1           # command active at the first plotted time
    inside = (ct > t_sec0 + t[0]) & (ct < t_sec0 + t[-1])
    cmd_t = np.concatenate([[t[0]], ct[inside] - t_sec0, [t[-1]]])
    cmd_u = np.concatenate([[cu[j0]], cu[inside], [cu[inside][-1] if inside.any() else cu[j0]]])
    keep = np.concatenate([[True], np.diff(cmd_u) != 0])                # only the changes (const plot)
    keep[-1] = True
    np.savetxt(f'{a.out}_cmd.csv', np.column_stack([cmd_t[keep], cmd_u[keep]]), fmt='%.4f', delimiter=',',
               header='t,cmd', comments='')
    print(f'{run_name}: section {t_rel[o0]:.2f}-{t_rel[o0] + a.length:.2f} s after the first window '
          f'(origin {o0}, {len(tk)} predictions, {len(tau)} ticks), p0 {p8["p0"]:g}, p1 {p8["p1"]:g}')
    print(f'  yaw RMSE at T_a in the section: deterministic {r_det:.1f}, flow + eq. 8 {r_flow:.1f} mrad/s; '
          f'whole run: {run_all["mse"]:.1f} / {run_all[METHOD]:.1f}')
    print(f'  -> {a.out}.pdf, .png')


if __name__ == '__main__':
    main()
