"""Inference time of the model folders in ONNX Runtime (requirement T3), for the gimbal Pi.

    ros2 run gimbal_predictor bench_models                         # all installed models
    ros2 run gimbal_predictor bench_models unet_m unet_mse --threads 1 2 3 --samples 4 8 16
    ros2 run gimbal_predictor bench_models unet_m --samples 8 --sustain 120   # thermal check

Needs numpy, onnxruntime and PyYAML only (no ROS, no torch). Prints one line per
model, thread count and M: median, 95th percentile and maximum of the call time,
and the time per network evaluation (median / (M * N)), from which another N
can be estimated. The CPU temperature, clock and throttle state are read before
and after, where the Pi exposes them. --csv also writes the table to a file.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from gimbal_predictor.residual_model import ResidualModel, find_model, list_models


def default_models_dir():
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory('gimbal_predictor')) / 'models'
    except Exception:   # not sourced: the source tree
        return Path(__file__).resolve().parents[1] / 'models'


def cpu_state():
    """'temp 54.0 C, 1500 MHz, throttled=0x0' with what is available."""
    parts = []
    try:
        parts.append(f'temp {int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000:.1f} C')
    except (OSError, ValueError):
        pass
    try:
        khz = int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text())
        parts.append(f'{khz / 1000:.0f} MHz')
    except (OSError, ValueError):
        pass
    try:
        out = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=2)
        if out.returncode == 0:
            parts.append(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return ', '.join(parts) or 'no CPU sensors'


def time_calls(model, m, reps, warmup, rng):
    context = np.zeros(model.spec.context_dim)
    noise = None if model.deterministic else rng.standard_normal((m, model.horizon, 3))
    for _ in range(warmup):
        model.sample(context, noise)
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter()
        model.sample(context, noise)
        ts[i] = time.perf_counter() - t0
    return ts * 1e3


def evaluations(model, m):
    return 1 if model.deterministic else m * int(model.meta['num_steps'])


def sustain(model, threads, m, seconds, rng):
    """Run back to back for `seconds`; print the call time and CPU state every 10 s."""
    print(f'\nsustained: {model.name}, {threads} threads, M {m}, {seconds:.0f} s')
    t_end, t_report, window = time.time() + seconds, time.time() + 10, []
    while time.time() < t_end:
        window.extend(time_calls(model, m, 5, 0, rng))
        if time.time() >= t_report or time.time() >= t_end:
            print(f'  median {np.median(window):7.1f} ms  max {np.max(window):7.1f} ms  ({cpu_state()})', flush=True)
            window, t_report = [], t_report + 10


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('models', nargs='*', help='model names or folder paths (default: all in --models-dir)')
    p.add_argument('--models-dir', default=None, help='default: installed share/gimbal_predictor/models')
    p.add_argument('--threads', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--samples', type=int, nargs='+', default=[1, 4, 8, 16, 32], help='M (flow models)')
    p.add_argument('--reps', type=int, default=30)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--sustain', type=float, default=0.0, metavar='S',
                   help='afterwards run the first model, largest thread count and M for S seconds')
    p.add_argument('--csv', help='also write the table to this file')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    models_dir = Path(args.models_dir) if args.models_dir else default_models_dir()
    names = args.models or list_models(models_dir)
    if not names:
        print(f'no models in {models_dir}', file=sys.stderr)
        return 1
    rng = np.random.default_rng(0)
    print(f'{os.cpu_count()} CPUs, models from {models_dir}; before: {cpu_state()}')
    header = ['model', 'kind', 'threads', 'M', 'N', 'median_ms', 'p95_ms', 'max_ms', 'per_eval_ms']
    print(f'{"model":14s} {"kind":13s} {"thr":>3s} {"M":>3s} {"N":>3s} {"median":>8s} {"p95":>8s} {"max":>8s} '
          f'{"per eval":>9s}  (ms)')
    rows = []
    for name in names:
        for threads in args.threads:
            model = ResidualModel(find_model(name, models_dir), threads=threads)
            kind = 'deterministic' if model.deterministic else 'flow'
            n = 1 if model.deterministic else int(model.meta['num_steps'])
            for m in ([1] if model.deterministic else args.samples):
                ts = time_calls(model, m, args.reps, args.warmup, rng)
                row = [model.name, kind, threads, m, n, np.median(ts), np.percentile(ts, 95), ts.max(),
                       np.median(ts) / evaluations(model, m)]
                rows.append(row)
                print(f'{row[0]:14s} {kind:13s} {threads:3d} {m:3d} {n:3d} {row[5]:8.1f} {row[6]:8.1f} '
                      f'{row[7]:8.1f} {row[8]:9.2f}', flush=True)
    print(f'after: {cpu_state()}')
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f'wrote {args.csv}')
    if args.sustain > 0:
        model = ResidualModel(find_model(names[0], models_dir), threads=max(args.threads))
        sustain(model, max(args.threads), 1 if model.deterministic else max(args.samples), args.sustain, rng)
    return 0


if __name__ == '__main__':
    sys.exit(main())
