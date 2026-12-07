#!/usr/bin/env python3
"""Export a checkpoint of train.py to a model folder of the predictor node.

    python3 tools/flow_predictor/export_onnx.py runs/unet/best.pt --name unet -N 10

Writes src/gimbal_predictor/models/<name>/ (or --out-dir/<name>):

    model.onnx   flow:          (context (B, d_c), noise (B, M, F, 3)) -> residual (B, M, F, 3)
                 deterministic: context (B, d_c) -> residual (B, 1, F, 3)
                 normalization and the N Euler steps (unrolled) are inside the graph; B and M are dynamic
    model.yaml   what the node needs to build the context and the rollout as in training
    eval_val*.txt, replay_weighting_val*.txt   reports copied from next to the checkpoint, if they exist

The exported graph is checked against PyTorch on contexts drawn from the
training statistics. Rebuild gimbal_predictor afterwards (colcon build), so
the folder is installed.
"""
import argparse
import datetime
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from evaluate import load_checkpoint

REPO = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO / 'src' / 'gimbal_predictor' / 'models'
OPSET = 17
TOLERANCE = 1e-4    # rad/s, ONNX Runtime vs PyTorch


class _Deterministic(nn.Module):
    """Regression model as a graph context -> residual (B, 1, F, 3)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context):
        return self.model.predict(context)[:, None]


def export(model, deterministic, num_steps, path):
    """Write the ONNX graph. Returns the exported torch module (for the check)."""
    # nn.MultiheadAttention's fused fast path (DiT, eval mode) has no ONNX export.
    torch.backends.mha.set_fastpath_enabled(False)
    f, d = model.horizon, model.dim
    context = model.ctx_mean[None].clone()
    if deterministic:
        module, args = _Deterministic(model).eval(), (context,)
        names, axes = ['context'], {'context': {0: 'batch'}, 'residual': {0: 'batch'}}
    else:
        module, args = model.sampler(num_steps).eval(), (context, torch.randn(1, 4, f, d))
        names = ['context', 'noise']
        axes = {'context': {0: 'batch'}, 'noise': {0: 'batch', 1: 'samples'},
                'residual': {0: 'batch', 1: 'samples'}}
    # TorchScript exporter: single file, M stays dynamic. The dynamo exporter gave wrong DiT outputs.
    with torch.no_grad():
        torch.onnx.export(module, args, str(path), input_names=names, output_names=['residual'],
                          dynamic_axes=axes, opset_version=OPSET, dynamo=False)
    return module


def check(module, model, deterministic, path, seed=0):
    """Max |ONNX Runtime - PyTorch| over a few batch sizes and M. Returns the error [rad/s]."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    gen = torch.Generator().manual_seed(seed)
    worst = 0.0
    for b, m in ((1, 1), (1, 32), (3, 8)):
        # in-distribution contexts: far outside the training range the flow amplifies float rounding
        context = model.ctx_mean + model.ctx_std * torch.randn(b, model.net.context_dim, generator=gen)
        feeds, args = {'context': context.numpy()}, (context,)
        if not deterministic:
            noise = torch.randn(b, m, model.horizon, model.dim, generator=gen)
            feeds['noise'], args = noise.numpy(), (context, noise)
        with torch.no_grad():
            ref = module(*args).numpy()
        out = session.run(None, feeds)[0]
        if out.shape != ref.shape:
            raise SystemExit(f'ONNX output shape {out.shape}, PyTorch {ref.shape}')
        worst = max(worst, float(np.abs(out - ref).max()))
    return worst


def metadata(name, checkpoint, ck, cfg, num_steps, imu_period, deterministic):
    return {
        'name': name,
        'model': ck['model'],
        'objective': ck.get('objective', 'flow'),
        'num_steps': None if deterministic else num_steps,
        'window': cfg.to_dict(),
        'imu_period': imu_period,
        'R_BA': np.asarray(ck['R_BA'], dtype=float).tolist(),
        'R_BA_source': (f'mounting of run {ck["deploy_run"]} (training used one R_BA per mounting group); '
                        'after remounting IMU A, measure it again and pass it with the node parameter mounting_file')
        if ck.get('deploy_run') else 'the single mounting of the training runs',
        'context_dim': cfg.context_dim,
        'context_layout': f'[v_cmd, w_cmd] x {cfg.cmd_history} commands (oldest first), v (/odom), '
                          f'IMU A gyro in B x {cfg.history} samples (oldest first)',
        'source': {'checkpoint': str(Path(checkpoint).resolve().relative_to(REPO))
                   if Path(checkpoint).resolve().is_relative_to(REPO) else str(checkpoint),
                   'epoch': ck['epoch'], 'val_loss': float(ck['val_loss']), 'splits': ck['splits'],
                   'net_args': ck['net_args']},
        'exported': datetime.datetime.now().isoformat(timespec='seconds'),
        'onnx_opset': OPSET,
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('checkpoint', help='best.pt of train.py')
    p.add_argument('--name', required=True, help='model folder name, used to select the model in the node')
    p.add_argument('-N', '--num-steps', type=int, default=10,
                   help='Euler steps, fixed in the graph (flow models; default %(default)s, as in evaluate.py)')
    p.add_argument('--imu-period', type=float, default=0.01,
                   help='s, IMU A report period during data collection (default %(default)s)')
    p.add_argument('--out-dir', default=str(MODELS_DIR), help='default %(default)s')
    p.add_argument('--force', action='store_true', help='overwrite an existing model folder')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.num_steps < 1:
        raise SystemExit('--num-steps must be >= 1')
    out = Path(args.out_dir) / args.name
    if out.exists() and not args.force:
        raise SystemExit(f'{out} exists, use --force to overwrite')

    model, cfg, ck = load_checkpoint(args.checkpoint, 'cpu')
    deterministic = ck.get('objective', 'flow') == 'mse'
    out.mkdir(parents=True, exist_ok=True)
    module = export(model, deterministic, args.num_steps, out / 'model.onnx')
    err = check(module, model, deterministic, out / 'model.onnx')
    if err > TOLERANCE:
        raise SystemExit(f'ONNX Runtime differs from PyTorch by {err:.2e} rad/s (> {TOLERANCE}), not exported')

    meta = metadata(args.name, args.checkpoint, ck, cfg, args.num_steps, args.imu_period, deterministic)
    with open(out / 'model.yaml', 'w') as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    for pattern in ('eval_val*.txt', 'replay_weighting_val*.txt'):
        for report in Path(args.checkpoint).parent.glob(pattern):
            shutil.copy(report, out / report.name)
    size = (out / 'model.onnx').stat().st_size / 1e6
    kind = 'deterministic' if deterministic else f'flow, N {args.num_steps}'
    print(f'{out}: {ck["model"]} ({kind}), {size:.1f} MB, max |ONNX - PyTorch| {err:.1e} rad/s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
