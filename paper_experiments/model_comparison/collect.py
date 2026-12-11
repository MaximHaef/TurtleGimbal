#!/usr/bin/env python3
"""Model comparison for the paper: accuracy (offline replay on the test runs) vs inference time on the gimbal Pi.

    python3 paper_experiments/model_comparison/collect.py

Reads only raw/ (filled by gather.sh) and writes results.csv, tables.md, tables.tex and
fig_rmse_vs_pi_time.{pdf,png} next to this file. See README.md for what each number means.
"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
TEST_RUNS = {'gimbal_floor_s5': 'Floor', 'chopsticks_random_s5': 'Chopsticks'}
CONFIGS = ['50ms/50ms', '100ms/50ms']   # predictor period / T_a; T_a = 50 ms throughout
PRIMARY = '50ms/50ms'                   # figure; predictor period of the live test
PI_THREADS = 2                          # configuration used in the node (taskset -c 1-3, 2 threads)
YAW = 2                                 # channel order wx, wy, wz

# (key, label, network size, kind, raw-file prefix, Pi/laptop benchmark model of the same architecture)
MODELS = [
    ('det', 'U-Net L, MSE', '2.4 M', 'deterministic', 'unet_mse_all', 'unet_mse'),
    ('unet_s', 'U-Net S, flow', '0.13 M', 'flow', 'unet_s_all', 'unet_s'),
    ('unet_m', 'U-Net M, flow', '0.42 M', 'flow', 'unet_m_all', 'unet_m'),
    ('lstm', 'LSTM (Lu et al.), MSE', '0.09 M', 'deterministic', 'lstm_all', 'lstm'),   # not timed on the Pi yet
]
SAMPLES = [8, 16, 32]
ABLATION_M = [8, 32]                    # U-Net M, eq. 8 with p0 = p1 = 0 exists for these


def short_cfg(c):
    return c.replace('ms', '')         # '50ms/50ms' -> '50/50'


def read_eval(path):
    """Yaw CRPS and 90 % coverage (and its ideal value at this M) from an evaluate.py report."""
    text = path.read_text()
    block = text.split('\nall, ')[1].split('\n\n')[0]
    crps = float(re.search(r'CRPS, horizon mean\s+\S+\s+\S+\s+(\S+)', block).group(1))
    cov = float(re.search(r'coverage of 90 %\s+\S+\s+\S+\s+(\S+)', block).group(1))
    ideal = float(re.search(r'90 % -> (\S+)', text).group(1))
    return crps, cov, ideal


def read_replay(name):
    """RMSE dict of a replay_weighting.py JSON and the mean ESS of eq. 8 per config from its text report."""
    rep = json.loads((RAW / 'replay' / f'{name}.json').read_text())
    text = (RAW / 'replay' / f'{name}.txt').read_text()
    block = text.split('\nall:')[1].split('\ncommand changes')[0]
    ess = {}
    for c in CONFIGS:
        period, ta = c.split('/')
        m = re.search(rf'^\s*{period}\s+{ta}\s+flow eq\.8(?:\s+\S+){{3}}\s+(\S+)', block, re.M)
        ess[c] = float(m.group(1)) if m else None
    return rep, ess


def read_bench(path):
    with open(path) as f:
        return {(r['model'], int(r['threads']), int(r['M'])): r for r in csv.DictReader(f)}


def pi_time(model, M):
    """Median and p95 on the Pi, 2 threads. Step 2 (pinned to cores 1-3) where it has the M, else step 1;
    bench_lstm.csv (pinned as step 2, written by hand, see the models README) if it exists."""
    for name in ('bench_cores.csv', 'bench_all.csv', 'bench_lstm.csv'):
        path = RAW / 'bench_pi' / name
        r = read_bench(path).get((model, PI_THREADS, M)) if path.exists() else None
        if r:
            return float(r['median_ms']), float(r['p95_ms']), name
    return None, None, None


def laptop_time(prefix, bench, M):
    """Laptop, 1 thread: the model itself if it was timed, else the benchmarked model of the same architecture."""
    lap = read_bench(RAW / 'bench_laptop.csv')
    r = lap.get((prefix, 1, M)) or lap[(bench, 1, M)]
    return float(r['median_ms'])


def collect():
    rows = []
    for key, label, size, kind, prefix, bench in MODELS:
        for M in ([1] if kind == 'deterministic' else SAMPLES):
            row = {'model': key, 'label': label, 'params': size, 'kind': kind, 'M': M, 'N': 1 if kind == 'deterministic' else 4,
                   'laptop_ms': laptop_time(prefix, bench, M)}
            row['pi_median_ms'], row['pi_p95_ms'], row['pi_source'] = pi_time(bench, M)
            for run, s in TEST_RUNS.items():
                if kind == 'deterministic':
                    # replay_weighting.py with --det <this network>; only its "det" and "physical" rows are used
                    rep, _ = read_replay(f'{prefix}_{run}')
                    for c in CONFIGS:
                        row[f'{s}_rmse_{c}'] = rep['rmse'][c]['det'][YAW]
                        row[f'{s}_mean_{c}'] = row[f'{s}_ess_{c}'] = None
                        row[f'{s}_physical_{c}'] = rep['rmse'][c]['physical'][YAW]
                    crps, _, _ = read_eval(RAW / 'eval' / f'{prefix}_{run}.txt')
                    row[f'{s}_crps'], row[f'{s}_cov90'], row[f'{s}_cov90_ideal'] = crps, None, None
                else:
                    rep, ess = read_replay(f'{prefix}_M{M}_{run}')
                    assert rep['M'] == M and rep['N'] == 4, (prefix, M, run)
                    for c in CONFIGS:
                        row[f'{s}_rmse_{c}'] = rep['rmse'][c]['flow eq.8'][YAW]
                        row[f'{s}_mean_{c}'] = rep['rmse'][c]['flow mean'][YAW]
                        row[f'{s}_ess_{c}'] = ess[c]
                    row[f'{s}_p0'], row[f'{s}_p1'] = rep['p0'], rep['p1']
                    row[f'{s}_crps'], row[f'{s}_cov90'], row[f'{s}_cov90_ideal'] = \
                        read_eval(RAW / 'eval' / f'{prefix}_M{M}_{run}.txt')
            rows.append(row)
    return rows


def ablation():
    """U-Net M: no weighting / eq. 8 with gyro noise only / eq. 8 tuned on s4, at T_a = 50 ms."""
    out = []
    for M in ABLATION_M:
        variants = {'No weighting (plain mean)': {}, 'Eq. 8, p0 = p1 = 0 (gyro noise only)': {},
                    'Eq. 8, p0, p1 tuned on s4': {}}
        for run, s in TEST_RUNS.items():
            tuned, ess_t = read_replay(f'unet_m_all_M{M}_{run}')
            gyro, ess_g = read_replay(f'unet_m_all_M{M}_{run}_gyro')
            assert gyro['p0'] == 0 and gyro['p1'] == 0 and gyro['M'] == M
            for c in CONFIGS:
                variants['No weighting (plain mean)'][(s, c)] = (tuned['rmse'][c]['flow mean'][YAW], float(M))
                variants['Eq. 8, p0 = p1 = 0 (gyro noise only)'][(s, c)] = (gyro['rmse'][c]['flow eq.8'][YAW], ess_g[c])
                variants['Eq. 8, p0, p1 tuned on s4'][(s, c)] = (tuned['rmse'][c]['flow eq.8'][YAW], ess_t[c])
        out += [(M, name, v) for name, v in variants.items()]
    return out


def physical(rows):
    det = next(r for r in rows if r['model'] == 'det')
    return {s: {c: det[f'{s}_physical_{c}'] for c in CONFIGS} for s in TEST_RUNS.values()}


def fmt_ms(x):
    return '–' if x is None else f'{x:.1f}'


def fmt(x):
    """rad/s -> mrad/s, one decimal (the differences between flow settings are a few mrad/s)."""
    return '–' if x is None else f'{1e3 * x:.1f}'


def write_csv(rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def write_md(rows, abl):
    phys = physical(rows)
    groups = [(s, c) for s in TEST_RUNS.values() for c in CONFIGS]
    head = ' | '.join(f'{s}, period {c.split("/")[0].replace("ms", " ms")}' for s, c in groups)
    L = ['<!-- generated by collect.py, do not edit -->', '',
         '### Table 1: yaw RMSE (mrad/s) at T_a = 50 ms on the test runs vs inference time on the Pi', '',
         'Each cell: no weighting (plain mean of the M candidates) / eq. 8 weighted mean (p0, p1 tuned on s4). '
         'MSE U-Net: its single prediction. Predictor period 50 ms and 100 ms.', '',
         f'| Model | M | Pi median (ms) | Pi p95 (ms) | {head} |',
         '|---|---|---|---|' + '---|' * len(groups)]
    for r in rows:
        cells = [fmt(r[f'{s}_rmse_{c}']) if r['kind'] == 'deterministic'
                 else f"{fmt(r[f'{s}_mean_{c}'])} / **{fmt(r[f'{s}_rmse_{c}'])}**" for s, c in groups]
        L.append(f"| {r['label']} | {r['M']} | {fmt_ms(r['pi_median_ms'])} | {fmt_ms(r['pi_p95_ms'])} | "
                 + ' | '.join(cells) + ' |')
    L.append('| Physical model only | – | – | – | ' + ' | '.join(fmt(phys[s][c]) for s, c in groups) + ' |')

    L += ['', '### Table 2: ablation of the eq. 8 weighting (U-Net M, T_a = 50 ms)', '',
          'Yaw RMSE (mrad/s); in brackets the mean effective sample size of the weights (M without weighting).', '',
          f'| M | Weighting | {head} |', '|---|---|' + '---|' * len(groups)]
    for M, name, v in abl:
        L.append(f'| {M} | {name} | ' + ' | '.join(f'{fmt(v[g][0])} ({v[g][1]:.1f})' for g in groups) + ' |')

    L += ['', '### Table 3: uncertainty of the candidates (yaw, whole 200 ms horizon)', '',
          'CRPS in mrad/s (for the MSE U-Net: mean absolute error of its single prediction). '
          '90 % band coverage: share of targets inside the central 90 % interval of the M candidates '
          '(interpolated quantiles); "ideal" is what a calibrated sampler reaches with M samples, 0.9 (M − 1)/(M + 1).', '',
          '| Model | M | Floor CRPS | Floor 90 % coverage (ideal) | Chopsticks CRPS | Chopsticks 90 % coverage (ideal) |',
          '|---|---|---|---|---|---|']
    for r in rows:
        cov = {s: '–' if r[f'{s}_cov90'] is None else f"{r[f'{s}_cov90']:.2f} ({r[f'{s}_cov90_ideal']:.2f})"
               for s in TEST_RUNS.values()}
        L.append(f"| {r['label']} | {r['M']} | {fmt(r['Floor_crps'])} | {cov['Floor']} | "
                 f"{fmt(r['Chopsticks_crps'])} | {cov['Chopsticks']} |")
    (HERE / 'tables.md').write_text('\n'.join(L) + '\n')


def write_tex(rows, abl):
    phys = physical(rows)
    groups = [(s, c) for s in TEST_RUNS.values() for c in CONFIGS]
    rule = ''.join(rf'\cmidrule(lr){{{5 + 2 * i}-{6 + 2 * i}}}' for i in range(len(groups)))
    L = ['% generated by collect.py, do not edit; needs booktabs. Yaw RMSE (mrad/s) at T_a = 50 ms.',
         '% Table 1: per period, w/o = plain mean of the M candidates, eq.8 = weighted mean (p0, p1 tuned on s4).',
         r'\begin{tabular}{ll' + 'r' * (2 + 2 * len(groups)) + '}', r'\toprule',
         r' & & \multicolumn{2}{c}{Pi 4 time (ms)} & ' +
         ' & '.join(rf'\multicolumn{{4}}{{c}}{{{s}}}' for s in TEST_RUNS.values()) + r' \\',
         ''.join(rf'\cmidrule(lr){{{5 + 4 * i}-{8 + 4 * i}}}' for i in range(len(TEST_RUNS))),
         r' & & & & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{c.split("/")[0].replace("ms", " ms")}}}'
                                   for _, c in groups) + r' \\',
         rule,
         r'Model & $M$ & median & p95 & ' + ' & '.join(['w/o', 'eq.~8'] * len(groups)) + r' \\', r'\midrule']
    for r in rows:
        if r['kind'] == 'deterministic':
            cells = [rf"\multicolumn{{2}}{{c}}{{{fmt(r[f'{s}_rmse_{c}'])}}}" for s, c in groups]
        else:
            cells = [f"{fmt(r[f'{s}_mean_{c}'])} & {fmt(r[f'{s}_rmse_{c}'])}" for s, c in groups]
        pi = ' & '.join('--' if x is None else f'{x:.1f}' for x in (r['pi_median_ms'], r['pi_p95_ms']))
        L.append(f"{r['label']} & {r['M']} & {pi} & " + ' & '.join(cells) + r' \\')
    L += [r'\midrule', 'Physical model & -- & -- & -- & ' +
          ' & '.join(rf"\multicolumn{{2}}{{c}}{{{fmt(phys[s][c])}}}" for s, c in groups) + r' \\',
          r'\bottomrule', r'\end{tabular}', '',
          '% Table 2: ablation of the eq. 8 weighting, U-Net M; in brackets the mean effective sample size.',
          r'\begin{tabular}{rl' + 'r' * len(groups) + '}', r'\toprule',
          r' & & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{s}}}' for s in TEST_RUNS.values()) + r' \\',
          ''.join(rf'\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(TEST_RUNS))),
          r'$M$ & Weighting & ' + ' & '.join(c.split('/')[0].replace('ms', ' ms') for _, c in groups) + r' \\', r'\midrule']
    tex_name = {'No weighting (plain mean)': 'none (plain mean)',
                'Eq. 8, p0 = p1 = 0 (gyro noise only)': r'eq.~8, $p_0 = p_1 = 0$',
                'Eq. 8, p0, p1 tuned on s4': r'eq.~8, $p_0, p_1$ tuned'}
    for i, (M, name, v) in enumerate(abl):
        if i and abl[i - 1][0] != M:
            L.append(r'\midrule')
        L.append(f'{M} & {tex_name[name]} & ' + ' & '.join(f'{fmt(v[g][0])} ({v[g][1]:.1f})' for g in groups) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    (HERE / 'tables.tex').write_text('\n'.join(L) + '\n')


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    ink, ink2, grid = '#1f1f1f', '#6b6b6b', '#e4e4e4'
    style = {  # fixed categorical order of the dataviz reference palette; marker shape as second cue
        'det': ('#00b894', 'D'), 'unet_s': ('#f47230', 's'), 'unet_m': ('#257de0', 'o'), 'lstm': ('#a463d6', 'v')}
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': ink2, 'axes.labelcolor': ink, 'xtick.color': ink2,
                         'ytick.color': ink2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True)
    for ax, s in zip(axes, TEST_RUNS.values()):
        ax.axvspan(70, 115, color='#f3f3f3', zorder=0, lw=0)
        ax.text(72, 0.98, 'over the\n70 ms budget', transform=ax.get_xaxis_transform(), va='top', color=ink2, fontsize=7)
        ax.grid(axis='y', color=grid, lw=0.6)
        curves = {}
        for key, *_ in MODELS:
            pts = [r for r in rows if r['model'] == key and r['pi_median_ms'] is not None]   # no Pi time: not plotted
            curves[key] = (pts, [r['pi_median_ms'] for r in pts], [1e3 * r[f'{s}_rmse_{PRIMARY}'] for r in pts])
        for key, label, *_ in MODELS:
            pts, x, y = curves[key]
            if not pts:
                continue
            color, marker = style[key]
            ax.plot(x, y, color=color, lw=2, marker=marker, ms=7, mfc=color, mew=2,
                    label=label, zorder=3, clip_on=False)
            other = curves['unet_m' if key == 'unet_s' else 'unet_s']
            for r, xi, yi in zip(pts, x, y):
                if r['kind'] == 'flow':
                    # label on the side away from the other flow curve
                    dy = 7 if yi >= np.interp(xi, other[1], other[2]) else -8
                    ax.annotate(f"M={r['M']}", (xi, yi), xytext=(0, dy), textcoords='offset points',
                                ha='center', va='bottom' if dy > 0 else 'top', color=ink2, fontsize=7)
        ax.set_title(f'{s} (test run s5)', color=ink, fontsize=9, loc='left')
        ax.set_xlim(0, 115)
        ax.margins(y=0.18)
        ax.set_xlabel('Inference time on the Pi 4, median, 2 threads (ms)')
    axes[0].set_ylabel('Yaw RMSE, T_a = 50 ms (mrad/s)')
    axes[1].legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.82), fontsize=7, labelcolor=ink)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(HERE / f'fig_rmse_vs_pi_time.{ext}', dpi=200)


def main():
    rows, abl = collect(), ablation()
    write_csv(rows)
    write_md(rows, abl)
    write_tex(rows, abl)
    plot(rows)
    print((HERE / 'tables.md').read_text())


if __name__ == '__main__':
    main()
