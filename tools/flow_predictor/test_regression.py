"""Tests for the deterministic baseline (regression.py).

    python3 -m pytest tools/flow_predictor -p no:cacheprovider
"""
import pytest
import torch

from regression import Regression
from test_flow_matching import D_R, make_net, random_context
from train import build_model


@pytest.mark.parametrize("kind", ["unet", "dit"])
def test_sample_is_deterministic(kind):
    model = Regression(make_net(kind, 7)).eval()
    ctx = random_context(3)
    out = model.sample(ctx, num_samples=5, num_steps=4)
    assert out.shape == (3, 5, 7, D_R)
    assert torch.equal(out, model.predict(ctx)[:, None].expand_as(out))
    assert torch.equal(out, model.sample(ctx, 5, 4, noise=torch.randn(3, 5, 7, D_R)))


@pytest.mark.parametrize("kind", ["unet", "dit"])
def test_same_parameters_as_flow_matching(kind):
    a = build_model(kind, 20, 211, {}, 'flow')
    b = build_model(kind, 20, 211, {}, 'mse')
    assert isinstance(b, Regression)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


@pytest.mark.parametrize("kind", ["unet", "dit"])
def test_learns_a_function_of_the_context(kind):
    torch.manual_seed(0)
    model = Regression(make_net(kind, 8))
    ctx = random_context(64)
    target = ctx[:, :D_R, None].transpose(1, 2).expand(-1, 8, -1) * torch.linspace(0, 1, 8)[None, :, None]
    model.set_normalization(ctx, target)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = model(target, ctx).item()
    for _ in range(300):
        loss = model(target, ctx)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first
    with torch.no_grad():
        assert (model.predict(ctx) - target).pow(2).mean() < 0.1 * target.var()
