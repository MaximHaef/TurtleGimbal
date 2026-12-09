"""Tests for the Gaussian baseline (gaussian_head.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tools/flow_predictor -p no:cacheprovider
"""
import numpy as np
import pytest
import torch

from dataset import WindowConfig
from gaussian_head import CovarianceHead, GaussianPredictor, condition_gaussian, gyro_noise_diag
from train import build_model

NET_ARGS = {'base_channels': 16, 'channel_mults': [1, 2], 'blocks_per_level': 1, 'cond_dim': 32,
            'context_hidden': 32}


def make_predictor(rank=3, features='backbone', seed=0):
    torch.manual_seed(seed)
    cfg = WindowConfig(horizon=7, history=5, cmd_history=2)
    mean = build_model('unet', cfg.horizon, cfg.context_dim, NET_ARGS, 'mse')
    with torch.no_grad():                       # non-trivial weights and normalization
        for p in mean.parameters():
            p.add_(0.05 * torch.randn_like(p))
        mean.res_std.copy_(torch.tensor([0.1, 0.2, 0.3]))
        mean.res_mean.copy_(torch.tensor([0.01, -0.02, 0.03]))
    ck = {'state_dict': mean.state_dict(), 'model': 'unet', 'net_args': NET_ARGS, 'objective': 'mse',
          'window': cfg.to_dict()}
    in_dim = NET_ARGS['cond_dim'] if features == 'backbone' else cfg.context_dim
    head = CovarianceHead(in_dim, cfg.horizon * 3, rank, hidden=16)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return GaussianPredictor(mean.eval(), head.eval(), features), cfg, ck


@pytest.mark.parametrize('features', ['backbone', 'context'])
def test_save_load_reproduces_outputs(tmp_path, features):
    model, cfg, ck = make_predictor(features=features)
    ctx = torch.randn(5, cfg.context_dim)
    mean, cov = model.predict(ctx)
    model.save(tmp_path / 'g.pt', ck, window=cfg.to_dict())
    loaded, cfg2, _ = GaussianPredictor.load(tmp_path / 'g.pt')
    mean2, cov2 = loaded.predict(ctx)
    assert cfg2 == cfg
    assert mean.shape == (5, cfg.horizon, 3) and cov.shape == (5, 3 * cfg.horizon, 3 * cfg.horizon)
    assert torch.equal(mean, mean2) and torch.equal(cov, cov2)
    # the mean is the MSE network's prediction, the covariance is symmetric positive definite
    assert torch.allclose(mean, model.mean_model.predict(ctx), atol=1e-6)
    assert torch.allclose(cov, cov.transpose(1, 2))
    assert torch.linalg.eigvalsh(cov).min() > 0


def test_loss_is_gaussian_nll():
    model, cfg, _ = make_predictor()
    x = torch.randn(4, NET_ARGS['cond_dim'])
    delta = torch.randn(4, 3 * cfg.horizon)
    L, diag = model.head.factors(x)
    full = torch.distributions.MultivariateNormal(torch.zeros_like(diag), L @ L.transpose(1, 2) + torch.diag_embed(diag))
    assert torch.allclose(model.head.loss(delta, x, reduction='none'), -full.log_prob(delta) / delta.shape[1], atol=1e-4)


def random_spd(b, d, gen):
    a = torch.randn(b, d, d, generator=gen, dtype=torch.float64)
    return a @ a.transpose(1, 2) + 0.1 * torch.eye(d, dtype=torch.float64)


def test_no_observation_returns_the_prior():
    gen = torch.Generator().manual_seed(0)
    mu, cov = torch.randn(3, 12, generator=gen, dtype=torch.float64), random_spd(3, 12, gen)
    q = [6, 7, 8]
    m, c = condition_gaussian(mu, cov, torch.zeros(3, 0, dtype=torch.float64), np.zeros(0), q)
    assert torch.equal(m, mu[:, q]) and torch.equal(c, cov[:, q][:, :, q])


def test_conditioning_matches_the_dense_formula():
    gen = torch.Generator().manual_seed(1)
    mu, cov = torch.randn(2, 12, generator=gen, dtype=torch.float64), random_spd(2, 12, gen)
    y = torch.randn(2, 6, generator=gen, dtype=torch.float64)
    r = gyro_noise_diag(2, [1e-4, 2e-4, 3e-4], 1e-2, 1e-3)
    assert np.allclose(r, [0.0111, 0.0112, 0.0113, 0.0121, 0.0122, 0.0123])
    q = [9, 10, 11]
    m, c = condition_gaussian(mu, cov, y, r, q)
    s = cov[:, :6, :6] + torch.diag(torch.as_tensor(r))
    k = cov[:, q, :6] @ torch.linalg.inv(s)
    assert torch.allclose(m, mu[:, q] + (k @ (y - mu[:, :6])[..., None])[..., 0])
    assert torch.allclose(c, cov[:, q][:, :, q] - k @ cov[:, :6, q])
    # an almost noise-free observation of a query dim pins it to the measurement
    m2, c2 = condition_gaussian(mu, cov, y, np.full(6, 1e-12), [3, 4, 5])
    assert torch.allclose(m2, y[:, 3:], atol=1e-6) and c2.abs().max() < 1e-6
