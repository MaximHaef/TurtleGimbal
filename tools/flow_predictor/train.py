#!/usr/bin/env python3
"""Train the flow-matching residual predictor on recorded runs.

    python3 tools/flow_predictor/train.py --data data/no_paper --model unet --out runs/unet

Writes into --out: best.pt (lowest validation loss, EMA weights, full config) and
log.csv. The residual is that of the IMU A gyro (d_r = 3). --objective mse trains
the deterministic baseline (regression.py); its validation loss is an MSE and not
comparable with the flow-matching loss. --model lstm is the LSTM of Lu et al.
(lstm.py), deterministic, so its objective is mse. Validation uses fixed noise and flow
times, so epochs are comparable. The test runs are only recorded in the checkpoint, never read (see evaluate.py).
"""
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import (ResidualDataset, default_config, find_runs, load_mounting, mounting_for, mounting_to_list,
                     split_runs)
from dit import DiT
from flow_matching import FlowMatching
from lstm import LSTMNet
from regression import Regression
from unet import UNet1D

D_R = 3                     # IMU A angular velocity


def build_model(kind, horizon, context_dim, net_args, objective='flow'):
    """objective 'flow': flow matching (the method); 'mse': deterministic baseline, same backbone.

    'lstm' is deterministic (its output ignores the flow sample) and needs objective 'mse'
    and net_args history and cmd_history (train.py adds them from the window config).
    """
    if kind == 'lstm' and objective != 'mse':
        raise ValueError('the LSTM is deterministic: use objective mse')
    cls = {'unet': UNet1D, 'dit': DiT, 'lstm': LSTMNet}[kind]
    head = {'flow': FlowMatching, 'mse': Regression}[objective]
    return head(cls(horizon, D_R, context_dim, **net_args))


def pick_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


@torch.no_grad()
def update_ema(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1.0 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


@torch.no_grad()
def validation_loss(model, loader, device, seed=0):
    """Mean flow-matching loss with the same noise and tau on every call."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    for residual, context in loader:
        noise = torch.randn(residual.shape, generator=gen).to(device)
        tau = torch.rand(len(residual), generator=gen).to(device)
        loss = model.loss(residual.to(device), context.to(device), tau=tau, noise=noise, reduction='none')
        total, n = total + loss.sum().item(), n + len(loss)
    return total / n


def fit(model, train_set, val_set, args, device, on_best, log=print):
    """Train in place. on_best(ema, epoch, val_loss) is called at each new best epoch."""
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen)
    val_loader = DataLoader(val_set, batch_size=1024)
    model.to(device)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(loader)
    warmup = min(args.warmup, max(steps // 10, 1))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, 0.01, total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps - warmup, 1))], milestones=[warmup])

    best, best_epoch, step, history = float('inf'), 0, 0, []
    for epoch in range(1, args.epochs + 1):
        t0, total, n = time.time(), 0.0, 0
        model.train()
        for residual, context in loader:
            loss = model(residual.to(device), context.to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            step += 1
            update_ema(ema, model, min(args.ema, (1 + step) / (10 + step)))   # short memory at the start
            total, n = total + loss.item(), n + 1
        val = validation_loss(ema, val_loader, device)
        row = {'epoch': epoch, 'train_loss': total / n, 'val_loss': val,
               'lr': opt.param_groups[0]['lr'], 'seconds': time.time() - t0}
        history.append(row)
        mark = ''
        if val < best:
            best, best_epoch, mark = val, epoch, ' *'
            on_best(ema, epoch, val)
        log(f'epoch {epoch:3d}  train {row["train_loss"]:.4f}  val {val:.4f}  {row["seconds"]:.0f} s{mark}')
        if epoch - best_epoch >= args.patience:
            log(f'no better validation loss for {args.patience} epochs, stopping')
            break
    return history


def parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', required=True, nargs='+', help='one or more directories with run directories')
    p.add_argument('--mounting', help='default <first --data>/imu_a_mounting.yaml; a file with groups gives '
                   'each run its own R_BA')
    p.add_argument('--deploy-run', help='with a groups file: the run whose mounting is stored as the model\'s R_BA '
                   '(the one the predictor node uses; replace it with a fresh measurement after remounting)')
    p.add_argument('--out', required=True, help='output directory')
    p.add_argument('--train-runs', nargs='+', default=['s1', 's2', 's3'])
    p.add_argument('--val-runs', nargs='+', default=['s4'])
    p.add_argument('--test-runs', nargs='+', default=['s5'])
    p.add_argument('--model', choices=['unet', 'dit', 'lstm'], default='unet')
    p.add_argument('--objective', choices=['flow', 'mse'],
                   help='flow matching, or the deterministic MSE baseline (default: mse for lstm, else flow)')
    p.add_argument('--dt', type=float, default=0.01, help='s (default %(default)s)')
    p.add_argument('--horizon', type=int, default=20, help='F (default %(default)s)')
    p.add_argument('--history', type=int, default=30, help='H (default %(default)s)')
    p.add_argument('--cmd-history', type=int, default=15, help='commands in the context (default %(default)s)')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--net-args', type=json.loads, default={},
                   help='JSON of network sizes, e.g. \'{"base_channels": 16, "channel_mults": [1, 2]}\' '
                        '(UNet1D / DiT / LSTMNet keyword arguments; default: their defaults)')
    p.add_argument('--warmup', type=int, default=500, help='steps')
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.objective is None:
        args.objective = 'mse' if args.model == 'lstm' else 'flow'
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    if (out / 'best.pt').exists():
        raise SystemExit(f'{out}/best.pt exists, choose another --out')
    out.mkdir(parents=True, exist_ok=True)

    cfg = default_config(dt=args.dt, horizon=args.horizon, history=args.history,
                         cmd_history=args.cmd_history)
    mounting = load_mounting(args.mounting or Path(args.data[0]) / 'imu_a_mounting.yaml')
    splits = split_runs(args.data, args.train_runs, args.val_runs, args.test_runs)
    if isinstance(mounting, dict):
        if not args.deploy_run:
            raise SystemExit('--mounting has several mountings: name the deployed one with --deploy-run')
        R_BA = mounting_for(mounting, find_runs(args.data, [args.deploy_run])[0].name)
    else:
        R_BA = mounting
    train_set = ResidualDataset(splits['train'], mounting, cfg, verbose=True)
    val_set = ResidualDataset(splits['val'], mounting, cfg, verbose=True)
    print(f'train {len(train_set)} windows, val {len(val_set)} windows, device {device}')

    net_args = {**args.net_args, 'dropout': args.dropout}
    if args.model == 'lstm':        # the LSTM unpacks the flat context into a sequence
        net_args.update(history=cfg.history, cmd_history=cfg.cmd_history)
    model = build_model(args.model, cfg.horizon, cfg.context_dim, net_args, args.objective)
    model.set_normalization(train_set.context, train_set.residual)
    if hasattr(model.net, 'set_output_bounds'):     # LSTM: eq. (20) of Lu et al. from the training residuals
        model.net.set_output_bounds(model._norm_res(train_set.residual))
    print(f'{args.model} ({args.objective}): {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters')

    def save(ema, epoch, val):
        torch.save({'state_dict': {k: v.cpu() for k, v in ema.state_dict().items()},
                    'model': args.model, 'objective': args.objective, 'net_args': net_args, 'window': cfg.to_dict(),
                    'R_BA': R_BA.tolist(), 'mounting': mounting_to_list(mounting), 'deploy_run': args.deploy_run,
                    'splits': {k: [str(d.name) for d in v] for k, v in splits.items()},
                    'args': vars(args), 'epoch': epoch, 'val_loss': val}, out / 'best.pt')

    rows = fit(model, train_set, val_set, args, device, save, log=lambda s: print(s, flush=True))
    with open(out / 'log.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
