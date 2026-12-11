#!/usr/bin/env python3
"""Find prediction origins where the flow candidates are bimodal, the MSE network averages the modes and eq. 8 picks one.

    python3 paper_experiments/multimodality/find_examples.py            # sample, rank, statistics, overview plots
    python3 paper_experiments/multimodality/find_examples.py --plot gimbal_floor_s5 403.84   # paper figure (one origin)

Per origin t_k of the test runs: M flow candidates (U-Net M, N = 4), the MSE network's prediction, the IMU A gyro
(truth) and the eq. 8 weights after n = 0 .. P gyro samples, with p0, p1 tuned on s4 (from
../model_comparison/raw/replay). The yaw candidate trajectories are split into two clusters (2-means over the
horizon). An origin is "bimodal" if the cluster centroids are at least --min-sep times the spread inside the
clusters apart and the smaller cluster holds at least --min-frac of the candidates.

Writes to this folder: stats.md (RMSE on bimodal vs other origins), examples.csv (ranked origins, see rank()),
overview_<run>.png (the best ranked ones), and with --plot fig_multimodal_example.{pdf,png}.
Sampled candidates are cached in cache/ (not in Git).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'flow_predictor'))
sys.path.insert(0, str(ROOT / 'src' / 'gimbal_control'))
from dataset import checkpoint_mounting, find_runs, load_run, make_windows, mounting_for, pack_context  # noqa: E402
from evaluate import load_checkpoint, sample_trajectories  # noqa: E402
from gimbal_control.proposal_weighting import effective_sample_size, log_weight_history  # noqa: E402
from replay_weighting import rest_gyro_variance  # noqa: E402

RUNS = ['gimbal_floor_s5', 'chopsticks_random_s5']
YAW = 2
STEP = 0.05                               # rad/s, change of the ω_z command that counts as a command step
SINCE_BINS = [(0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, np.inf)]   # s after the last command step
# dataviz reference palette, same roles as ../model_comparison: MSE aqua, flow blue
C_MSE, C_FLOW, C_TRUTH, C_GRAY = '#00b894', '#257de0', '#1f1f1f', '#8a8a8a'


class Data:
    """Windows of one run with everything the search and the plot need."""

    def __init__(self, run, cfg):
        w = make_windows(run, cfg)
        self.t, self.phys, self.truth = w['t'], w['phys'], w['target']
        self.cmd_const = w['cmd_const']
        u_v = np.concatenate([w['u_hist'].reshape(len(self.t), -1), w['v'][:, None]], axis=1)
        self.context = pack_context(torch.as_tensor(u_v).float(), torch.as_tensor(w['imu_hist']).float())
        self.run = run


class SampleSet:
    def __init__(self, d):
        self.context, self.phys = d.context, torch.as_tensor(d.phys).float()


def tuned_p(M, run):
    rep = json.loads((HERE.parent / 'model_comparison' / 'raw' / 'replay' / f'unet_m_all_M{M}_{run}.json').read_text())
    return rep['p0'], rep['p1']


def two_means(x, iters=15):
    """x (B, M, F) -> labels (B, M) in {0, 1}, centroids (B, 2, F). Init: the two farthest candidates."""
    B, M, _ = x.shape
    d = ((x[:, :, None] - x[:, None]) ** 2).sum(-1)                      # (B, M, M)
    flat = d.reshape(B, -1).argmax(1)
    c = np.stack([x[np.arange(B), flat // M], x[np.arange(B), flat % M]], 1)
    for _ in range(iters):
        dist = ((x[:, :, None] - c[:, None]) ** 2).sum(-1)               # (B, M, 2)
        lab = dist.argmin(-1)
        for j in (0, 1):
            m = (lab == j)[..., None]
            n = m.sum(1)
            c[:, j] = np.where(n > 0, (x * m).sum(1) / np.maximum(n, 1), c[:, j])
    return lab, c


def analyse(d, origins, props, det, sigma2, p0, p1, P, a):
    """Per-origin metrics (dict of arrays)."""
    yaw = props[..., YAW]                                                # (B, M, F)
    F = yaw.shape[-1]
    lab, c = two_means(yaw)
    frac = lab.mean(1)
    frac_min = np.minimum(frac, 1 - frac)
    rms = lambda z: np.sqrt((z ** 2).mean(-1))                           # noqa: E731
    sep = rms(c[:, 0] - c[:, 1])
    own = np.take_along_axis(c, lab[..., None].repeat(F, -1), 1)          # (B, M, F)
    within = np.sqrt(((yaw - own) ** 2).mean((1, 2)))
    truth = d.truth[origins][..., YAW]                                   # (B, F)
    det_y = (d.phys[origins] + det[origins])[..., YAW]
    d_truth = np.stack([rms(truth - c[:, j]) for j in (0, 1)], 1)
    d_det = np.stack([rms(det_y - c[:, j]) for j in (0, 1)], 1)
    correct = d_truth.argmin(1)
    hist = log_weight_history(props, d.truth[origins, :P], sigma2, p0, p1)   # (B, P + 1, M)
    w = np.exp(hist)
    mass = (w * (lab == correct[:, None])[:, None]).sum(-1)              # (B, P + 1)
    # replay error at t + T_a, averaged over the controller ticks n = 0 .. P - 1 (as replay_weighting.py)
    err = {k: np.zeros(len(origins)) for k in ('det', 'flow mean', 'flow eq.8', 'physical')}
    for n in range(P):
        i = n + a - 1
        tr = truth[:, i]
        err['det'] += (det_y[:, i] - tr) ** 2 / P
        err['flow mean'] += (yaw[:, :, i].mean(1) - tr) ** 2 / P
        err['flow eq.8'] += ((w[:, n] * yaw[:, :, i]).sum(1) - tr) ** 2 / P
        err['physical'] += (d.phys[origins, i, YAW] - tr) ** 2 / P
    ct, w_cmd = d.run['cmd_t'], d.run['u'][:, 1]
    steps = ct[1:][np.abs(np.diff(w_cmd)) > STEP]
    j = np.searchsorted(steps, d.t[origins], side='right') - 1
    since = np.where(j >= 0, d.t[origins] - steps[np.clip(j, 0, None)], np.inf)
    return {'t': d.t[origins], 'since_step': since, 'spread': yaw[:, :, a - 1].std(1), 'sep': sep, 'within': within, 'score': sep / np.maximum(within, 1e-9),
            'frac_min': frac_min, 'det_between': d_det.min(1) / np.maximum(sep, 1e-9),
            'truth_fit': d_truth.min(1) / np.maximum(sep, 1e-9), 'mass_end': mass[:, P - 1],
            'ess_end': effective_sample_size(hist[:, P - 1]), 'cmd_const': d.cmd_const[origins],
            **{f'sq_{k}': v for k, v in err.items()}}


def load(a, run_name, flow, det_model, cfg, ck):
    dirs = find_runs(a.data, [run_name])
    run = load_run(dirs[0], mounting_for(checkpoint_mounting(ck, a.mounting), dirs[0].name))
    d = Data(run, cfg)
    origins = np.arange(0, len(d.t), a.stride)
    cache = HERE / 'cache' / f'{run_name}_M{a.num_samples}_N{a.num_steps}_s{a.stride}.npz'
    if cache.exists() and np.load(cache)['flow_ckpt'].item() == str(a.flow):
        props = np.load(cache)['props']
    else:
        print(f'{run_name}: sampling {len(origins)} origins, M {a.num_samples}', flush=True)
        props = sample_trajectories(flow, SampleSet(d), torch.as_tensor(origins), a.num_samples, a.num_steps,
                                    torch.device('cpu')).numpy()
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, props=props.astype(np.float32), flow_ckpt=str(a.flow))
    with torch.no_grad():                              # cheap, so never cached
        det = torch.cat([det_model.predict(c) for c in d.context.split(2048)]).numpy()
    return d, origins, props.astype(np.float64), det.astype(np.float64), rest_gyro_variance(run)


def stats_table(res, a):
    methods = ('det', 'flow mean', 'flow eq.8', 'physical')
    head = ['| Run | Origins | Share | Candidate spread at T_a | MSE U-Net | Flow, plain mean | Flow, eq. 8 '
            '| eq. 8 vs MSE | eq. 8 vs plain mean | Physical |', '|---|---|---|---|---|---|---|---|---|---|']

    def line(name, r, m):
        e = {k: 1e3 * np.sqrt(r[f'sq_{k}'][m].mean()) for k in methods}
        return (f"| {name} | {m.sum()} | {m.mean():.0%} | {1e3 * r['spread'][m].mean():.0f} | {e['det']:.1f} | "
                f"{e['flow mean']:.1f} | {e['flow eq.8']:.1f} | {100 * (e['flow eq.8'] / e['det'] - 1):+.0f} % | "
                f"{100 * (e['flow eq.8'] / e['flow mean'] - 1):+.1f} % | {e['physical']:.1f} |")

    L = [f'Yaw RMSE (mrad/s) at T_a = {a.lead_ms:.0f} ms, predictor period {a.period_ms:.0f} ms (averaged over the '
         f'controller ticks of one period, as replay_weighting.py), U-Net M flow M = {a.num_samples}, N = {a.num_steps}, '
         f'eq. 8 with p0, p1 tuned on s4, origin stride {a.stride}. Candidate spread: mean standard deviation of the '
         f'M candidates at t_k + T_a (mrad/s).', '',
         f'### By time since the last command step (|Δω_z,cmd| > {STEP} rad/s)', ''] + head
    for run, r in res.items():
        for lo, hi in SINCE_BINS:
            m = (r['since_step'] >= lo) & (r['since_step'] < hi) if np.isfinite(hi) else r['since_step'] >= lo
            L.append(line(f'{run}: {lo:.1f}–{hi:.1f} s' if np.isfinite(hi) else f'{run}: ≥ {lo:.1f} s or none', r, m))
        L.append(line(f'{run}: all', r, np.ones(len(r['t']), bool)))
    L += ['', f'### Bimodal candidates (2-means over the horizon: centroid separation ≥ {a.min_sep} × spread inside the '
          f'clusters, smaller cluster ≥ {a.min_frac:.0%} of the candidates)', ''] + head
    for run, r in res.items():
        bi = (r['score'] >= a.min_sep) & (r['frac_min'] >= a.min_frac)
        L += [line(f'{run}: bimodal', r, bi), line(f'{run}: other', r, ~bi)]
    return '\n'.join(L) + '\n'


def rank(r, a):
    """Origins where the candidates split (separation >= --rank-sep, smaller cluster >= --min-frac), eq. 8 beats the
    MSE network, at least half of that gain comes from the weighting (eq. 8 vs plain mean), and the weights end with
    > 70 % on the cluster the gyro follows. Sorted by the RMSE gain over the MSE network."""
    e = {k: np.sqrt(r[f'sq_{k}']) for k in ('det', 'flow mean', 'flow eq.8')}
    gain, by_weighting = e['det'] - e['flow eq.8'], e['flow mean'] - e['flow eq.8']
    ok = (r['score'] >= a.rank_sep) & (r['frac_min'] >= a.min_frac) & (gain > 0) & (by_weighting > 0.5 * gain) \
        & (r['mass_end'] > 0.7)
    idx = np.where(ok)[0]
    return idx[np.argsort(-gain[idx])]


def draw(ax, d, run, o_idx, props, det, hist, n, P, title, weighted):
    """One panel: history, candidates (alpha by weight after n gyro samples), MSE, eq. 8 / mean, truth."""
    dt = 0.01
    tk = d.t[o_idx]
    F = props.shape[1]
    tf = (np.arange(1, F + 1) * dt) * 1e3
    it, g = run['imu_t'], run['gyro'][:, YAW]
    hm = (it > tk - 0.3) & (it <= tk + F * dt + 1e-9)
    ct, cu = run['cmd_t'], run['u'][:, 1]
    cm = (ct > tk - 0.3) & (ct <= tk + F * dt)
    ax.step((ct[cm] - tk) * 1e3, cu[cm], where='post', color=C_GRAY, lw=1.2, label='command ω_z')
    w = np.exp(hist[n])
    alpha = 0.15 + 0.85 * w / w.max() if weighted else np.full(len(w), 0.45)
    for m in range(props.shape[0]):
        ax.plot(tf, props[m, :, YAW], color=C_FLOW, lw=0.8, alpha=alpha[m], zorder=2)
    ax.plot([], [], color=C_FLOW, lw=0.8, alpha=0.6, label='flow candidates')
    if weighted:
        ax.plot(tf, (w[:, None] * props[:, :, YAW]).sum(0), color=C_FLOW, lw=2.4, label='eq. 8 weighted mean', zorder=4)
        ax.axvspan(0, n * dt * 1e3, color='#eef4fc', zorder=0, lw=0)
        ax.text(n * dt * 1e3 / 2, 0.02, f'{n} gyro\nsamples', transform=ax.get_xaxis_transform(), ha='center',
                va='bottom', fontsize=6.5, color=C_GRAY)
    else:
        ax.plot(tf, props[:, :, YAW].mean(0), color=C_FLOW, lw=2.4, ls=(0, (4, 2)), label='plain mean', zorder=4)
    ax.plot(tf, det[:, YAW], color=C_MSE, lw=2.4, label='MSE U-Net', zorder=5)
    known = hm & (it <= tk + n * dt + 1e-6)            # measured by the time of this panel
    later = hm & (it >= it[known][-1])
    ax.plot((it[known] - tk) * 1e3, g[known], color=C_TRUTH, lw=1.4, label='IMU A gyro, measured', zorder=6)
    ax.plot((it[later] - tk) * 1e3, g[later], color=C_TRUTH, lw=1.2, ls=(0, (2, 1.5)),
            label='IMU A gyro, not yet measured', zorder=6)
    ax.axvline(0, color=C_GRAY, lw=0.8, ls=':')
    ax.set_title(title, fontsize=8.5, loc='left', color=C_TRUTH)
    ax.set_xlabel('time from t_k (ms)')


def plot_example(a, res_data, run_name, t_rel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d, origins, props, det, sigma2, p0, p1 = res_data[run_name]
    t0 = d.t[0]
    k = int(np.argmin(np.abs(d.t[origins] - t0 - t_rel)))
    o = origins[k]
    hist = log_weight_history(props[k], d.truth[o, :a.P], sigma2, p0, p1)
    det_traj = d.phys[o] + det[o]
    plt.rcParams.update({'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': C_GRAY, 'xtick.color': C_GRAY, 'ytick.color': C_GRAY})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    draw(axes[0], d, d.run, o, props[k], det_traj, hist, 0, a.P, '(a) at t_k: no gyro sample yet', False)
    draw(axes[1], d, d.run, o, props[k], det_traj, hist, a.P - 1, a.P,
         f'(b) at t_k + {(a.P - 1) * 10} ms: weighted with the gyro (eq. 8)', True)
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
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'fig_multimodal_example.{ext}', dpi=200)
    print(f'{run_name} t = {d.t[o] - t0:.2f} s (origin {o}), M {a.num_samples}, p0 {p0:g}, p1 {p1:g} -> '
          f'{HERE / "fig_multimodal_example.png"}')


def overview(a, res_data, run_name, r, order, n_show=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d, origins, props, det, sigma2, p0, p1 = res_data[run_name]
    picked, times = [], []
    for k in order:                                    # skip origins less than 0.5 s from an already picked one
        if all(abs(r['t'][k] - t) > 0.5 for t in times):
            picked.append(k)
            times.append(r['t'][k])
        if len(picked) == n_show:
            break
    if not picked:
        return
    fig, axes = plt.subplots(2, (len(picked) + 1) // 2, figsize=(3.0 * ((len(picked) + 1) // 2), 4.8), squeeze=False)
    for ax, k in zip(axes.flat, picked):
        o = origins[k]
        hist = log_weight_history(props[k], d.truth[o, :a.P], sigma2, p0, p1)
        draw(ax, d, d.run, o, props[k], d.phys[o] + det[o], hist, a.P - 1, a.P,
             f't = {d.t[o] - d.t[0]:.2f} s, MSE err² − eq.8 err²\n= {r["sq_det"][k] - r["sq_flow eq.8"][k]:.2e}', True)
        ax.set_xlim(-300, 200)
    fig.tight_layout()
    fig.savefig(HERE / f'overview_{run_name}.png', dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--flow', default=str(ROOT / 'runs/unet_m_all/best.pt'))
    p.add_argument('--det', default=str(ROOT / 'runs/unet_mse_all/best.pt'))
    p.add_argument('--data', nargs='+', default=[str(ROOT / 'data/no_paper'), str(ROOT / 'bags')])
    p.add_argument('--mounting', default=str(ROOT / 'tools/flow_predictor/imu_a_mountings.yaml'))
    p.add_argument('-M', '--num-samples', type=int, default=16)
    p.add_argument('-N', '--num-steps', type=int, default=4)
    p.add_argument('--stride', type=int, default=2, help='every n-th origin')
    p.add_argument('--period-ms', type=float, default=50)
    p.add_argument('--lead-ms', type=float, default=50)
    p.add_argument('--min-sep', type=float, default=2.0)
    p.add_argument('--min-frac', type=float, default=0.2)
    p.add_argument('--rank-sep', type=float, default=1.5, help='separation needed for the ranked examples')
    p.add_argument('--plot', nargs=2, metavar=('RUN', 'T'), help='figure of the origin nearest to T s after the first window')
    a = p.parse_args()
    a.P, a.a = round(a.period_ms / 10), round(a.lead_ms / 10)
    torch.set_num_threads(2)

    flow, cfg, ck = load_checkpoint(a.flow, torch.device('cpu'))
    det_model, cfg_d, ck_d = load_checkpoint(a.det, torch.device('cpu'))
    assert ck.get('objective', 'flow') == 'flow' and ck_d['objective'] == 'mse' and cfg == cfg_d
    res_data, res = {}, {}
    for run in ([a.plot[0]] if a.plot else RUNS):
        d, origins, props, det, sigma2 = load(a, run, flow, det_model, cfg, ck)
        p0, p1 = tuned_p(a.num_samples, run)
        res_data[run] = (d, origins, props, det, sigma2, p0, p1)
        if not a.plot:
            res[run] = analyse(d, origins, props, det, sigma2, p0, p1, a.P, a.a)
    if a.plot:
        plot_example(a, res_data, a.plot[0], float(a.plot[1]))
        return
    text = stats_table(res, a)
    (HERE / 'stats.md').write_text(f'<!-- generated by find_examples.py, det = {Path(a.det).parent.name} -->\n\n' + text)
    print(text)
    rows = []
    for run, r in res.items():
        order = rank(r, a)
        overview(a, res_data, run, r, order)
        t0 = res_data[run][0].t[0]
        for k in order[:30]:
            rows.append(f"{run},{r['t'][k] - t0:.2f},{r['since_step'][k]:.2f},{r['score'][k]:.1f},{r['frac_min'][k]:.2f},{r['det_between'][k]:.2f},"
                        f"{r['truth_fit'][k]:.2f},{r['mass_end'][k]:.2f},{1e3 * np.sqrt(r['sq_det'][k]):.0f},{1e3 * np.sqrt(r['sq_flow mean'][k]):.0f},"
                        f"{1e3 * np.sqrt(r['sq_flow eq.8'][k]):.0f},{int(r['cmd_const'][k])}")
        print(f'{run}: {len(order)} ranked origins')
    (HERE / 'examples.csv').write_text('run,t_s,since_step_s,separation,frac_min,det_between,truth_fit,mass_correct,'
                                       'err_mse_mrad,err_mean_mrad,err_eq8_mrad,cmd_const\n' + '\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
