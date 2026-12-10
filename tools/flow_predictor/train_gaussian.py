#!/usr/bin/env python3
"""Train the covariance head of the Gaussian baseline (gaussian_head.py) on a frozen MSE network.

    python3 tools/flow_predictor/train_gaussian.py --mean runs/unet_mse_all/best.pt --data data/no_paper bags \\
        --mounting tools/flow_predictor/imu_a_mountings.yaml --rank 4 --out runs/gauss_r4_all

The mean is the MSE network's prediction (frozen), so the conditioned Gaussian starts from exactly the MSE
baseline. The head learns Sigma = L L^T + diag(exp(s)) of the normalized residual over the whole horizon by
the Gaussian negative log-likelihood (per dimension), with the train and validation runs of the mean
checkpoint. The frozen features (context encoding and mean) are computed once, then train.fit trains the
head with its warmup, EMA and early stopping on the validation NLL. Writes best.pt (self-contained: it holds
the mean checkpoint too) and log.csv to --out.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from dataset import ResidualDataset, checkpoint_mounting, find_runs
from gaussian_head import CovarianceHead, GaussianPredictor, model_from_checkpoint
from train import fit, pick_device


@torch.no_grad()
def frozen_features(model, ds, batch=2048):
    """delta = normalized residual - normalized mean (N, D), head input (N, in_dim)."""
    deltas, feats = [], []
    mm = model.mean_model
    for s in range(0, len(ds), batch):
        ctx, res = ds.context[s:s + batch], ds.residual[s:s + batch]
        mean, x = model.mean_and_features(ctx)
        deltas.append(mm._norm_res(res).reshape(len(res), -1) - mean)
        feats.append(x)
    return torch.cat(deltas), torch.cat(feats)


def calibration(head, delta, x):
    """Per-dimension NLL, and the share of normalized deltas inside the marginal central 90 % interval."""
    with torch.no_grad():
        nll = head.loss(delta, x).item()
        L, diag = head.factors(x)
        sd = torch.sqrt((L ** 2).sum(-1) + diag)
        cover = ((delta.abs() / sd) <= 1.6448536).float().mean().item()
    return nll, cover


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--mean', required=True, help='MSE checkpoint of train.py (--objective mse), kept frozen')
    p.add_argument('--data', required=True, nargs='+')
    p.add_argument('--mounting', help="IMU A mounting file instead of the mean checkpoint's")
    p.add_argument('--out', required=True)
    p.add_argument('--rank', type=int, default=4, help='r, columns of L')
    p.add_argument('--features', choices=['backbone', 'context'], default='backbone',
                   help="head input: the frozen backbone's context encoding, or the normalized context (own encoder)")
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=500, help='steps')
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu')
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    if (out / 'best.pt').exists():
        raise SystemExit(f'{out}/best.pt exists, choose another --out')
    out.mkdir(parents=True, exist_ok=True)

    mean_ck = torch.load(args.mean, map_location='cpu', weights_only=True)
    if mean_ck.get('objective') != 'mse':
        raise SystemExit('--mean needs a deterministic (--objective mse) checkpoint')
    mean_model, cfg = model_from_checkpoint(mean_ck)
    mounting = checkpoint_mounting(mean_ck, args.mounting)
    sets = {s: ResidualDataset(find_runs(args.data, mean_ck['splits'][s]), mounting, cfg, verbose=True)
            for s in ('train', 'val')}
    size = cfg.horizon * mean_model.dim
    in_dim = mean_model.net.context_encoder.net[-1].out_features if args.features == 'backbone' else cfg.context_dim
    model = GaussianPredictor(mean_model, CovarianceHead(in_dim, size, args.rank, args.hidden, args.layers),
                              args.features)
    data = {s: frozen_features(model, ds) for s, ds in sets.items()}
    model.head.set_normalization(data['train'][1])
    print(f'train {len(sets["train"])} windows, val {len(sets["val"])} windows; head '
          f'{sum(q.numel() for q in model.head.parameters()) / 1e3:.0f} k parameters, rank {args.rank}, '
          f'features {args.features}')
    # reference: one constant diagonal Gaussian (per-dimension variance of the training deltas)
    var = data['train'][0].var(0)
    for s in ('train', 'val'):
        d = data[s][0]
        ref = (0.5 * (d ** 2 / var + torch.log(2 * np.pi * var))).mean().item()
        print(f'{s}: constant diagonal Gaussian NLL {ref:.4f} per dimension')

    def save(ema, epoch, val):
        model.head.load_state_dict(ema.state_dict())
        model.save(out / 'best.pt', mean_ck, window=cfg.to_dict(), splits=mean_ck['splits'],
                   mounting=mean_ck.get('mounting'), R_BA=mean_ck['R_BA'], mean_path=str(args.mean),
                   args=vars(args), epoch=epoch, val_loss=val)

    head = model.head
    rows = fit(head, TensorDataset(*data['train']), TensorDataset(*data['val']), args, pick_device(args.device), save,
               log=lambda s: print(s, flush=True))
    with open(out / 'log.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best, _, ck = GaussianPredictor.load(out / 'best.pt')
    for s in ('train', 'val'):
        nll, cover = calibration(best.head, *data[s])
        print(f'best epoch {ck["epoch"]}, {s}: NLL {nll:.4f} per dimension, marginal 90 % coverage {cover:.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
