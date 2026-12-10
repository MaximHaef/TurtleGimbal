"""Tests for the LSTM of Lu et al. (lstm.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tools/flow_predictor/test_lstm.py -p no:cacheprovider
"""
import pytest
import torch

from layers import pack_context
from lstm import LSTMNet, command_index
from regression import Regression
from train import build_model

F, H, L = 6, 8, 4       # test values only


def make(**kw):
    return LSTMNet(F, 3, 2 * L + 1 + 3 * H, history=H, cmd_history=L, hidden=16, **kw)


def context(b, gen=None):
    u = torch.randn(b, L, 2, generator=gen)
    v = torch.randn(b, 1, generator=gen)
    omega = torch.randn(b, H, 3, generator=gen)
    return pack_context(torch.cat([u.flatten(1), v], dim=1), omega), u, v, omega


def test_command_index():
    assert command_index(30, 15).tolist() == [i // 2 for i in range(30)]
    assert command_index(8, 4).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    idx = command_index(7, 3)
    assert idx[-1] == 2 and idx[0] >= 0 and (idx.diff() >= 0).all()


def test_sequence_holds_the_right_features():
    net = make(frames=3)
    ctx, u, v, omega = context(2)
    seq = net.sequence(ctx)
    assert seq.shape == (2, H - 2, 6 * 3)
    last, prev = seq[:, -1, :6], seq[:, -1, 6:12]      # frame j = H-1, then j = H-2
    assert torch.equal(last[:, :3], omega[:, -1]) and torch.equal(last[:, 3:5], u[:, -1])
    assert torch.equal(last[:, 5], v[:, 0]) and torch.equal(prev[:, :3], omega[:, -2])
    assert torch.equal(seq[:, 0, 12:15], omega[:, 0])  # first step: oldest sample in the oldest frame


def test_wrong_context_dim():
    with pytest.raises(ValueError, match='context_dim'):
        LSTMNet(F, 3, 50, history=H, cmd_history=L)


def test_flow_objective_refused():
    with pytest.raises(ValueError, match='mse'):
        build_model('lstm', F, 2 * L + 1 + 3 * H, {'history': H, 'cmd_history': L}, 'flow')


def test_output_matrix_has_unit_spectral_norm_and_bounded_output():
    net = make(bound_margin=None, out_gain=1.0).eval()
    with torch.no_grad():
        net.out_weight.mul_(50.0)
        net.out_bias.zero_()
    assert torch.isclose(torch.linalg.matrix_norm(net.output_matrix(), ord=2), torch.tensor(1.0), atol=1e-5)
    ctx = 100 * context(64)[0]
    y = net(None, None, net.encode_context(ctx))
    assert y.shape == (64, F, 3)
    assert (y.flatten(1).norm(dim=1) <= 16 ** 0.5).all()      # ||W_bar h|| <= ||h|| < sqrt(hidden)


def test_projection_only_in_eval():
    net = make()
    net.set_output_bounds(0.1 * torch.randn(100, F, 3))
    assert torch.isfinite(net.bound_mag).all() and torch.isfinite(net.bound_rate).all()
    with torch.no_grad():
        net.out_weight.normal_()
        net.out_bias.fill_(5.0)                           # far outside the bounds
    cond = torch.rand(4, 16)
    y_train = net.train()(None, None, cond)
    y = net.eval()(None, None, cond)
    assert (y_train.abs() > net.bound_mag).any()
    assert (y.abs() <= net.bound_mag + 1e-6).all()
    assert (y.diff(dim=1).abs() <= net.bound_rate + 1e-6).all()


def test_no_margin_no_bounds():
    net = make(bound_margin=None, out_gain=1.0)
    net.set_output_bounds(torch.randn(10, F, 3))
    assert torch.isinf(net.bound_mag).all() and net.out_gain == 1.0


def test_auto_gain_covers_the_largest_residual():
    net = make()
    res = torch.randn(50, F, 3)
    net.set_output_bounds(res)
    assert torch.isclose(net.out_gain * 16 ** 0.5, res.flatten(1).norm(dim=1).max())
    assert torch.isclose(torch.linalg.matrix_norm(net.output_matrix(), ord=2), net.out_gain, rtol=1e-5)
    net.set_output_bounds(0.01 * res)
    assert net.out_gain == 1.0                            # never below the paper's gain


def test_gain_survives_a_checkpoint():
    a, b = make(), make()
    a.set_output_bounds(torch.randn(50, F, 3))
    b.load_state_dict(a.state_dict())
    assert b.out_gain == a.out_gain and torch.equal(b.bound_rate, a.bound_rate)


def test_learns_a_function_of_the_context():
    torch.manual_seed(0)
    model = Regression(make(bound_margin=None))
    ctx, _, _, omega = context(128)
    target = omega[:, -1:, :] * torch.linspace(1, 0, F)[None, :, None]     # decay of the newest gyro sample
    model.set_normalization(ctx, target)
    model.net.set_output_bounds(model._norm_res(target))   # gain 'auto' (the paper's gain 1 caps this target)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = model(target, ctx).item()
    for _ in range(300):
        loss = model(target, ctx)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first
    with torch.no_grad():
        assert (model.eval().predict(ctx) - target).pow(2).mean() < 0.1 * target.var()
