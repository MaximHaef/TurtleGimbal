"""ONNX export (export_onnx.py) and the predictor node's model and context code.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tools/flow_predictor/test_export.py -p no:cacheprovider

Checks that the node gets the same numbers as training: the context of
gimbal_predictor.context equals that of dataset.make_windows, and the ONNX
model in ResidualModel equals the PyTorch model.
"""
import numpy as np
import pytest
import torch
import yaml

pytest.importorskip('onnxruntime')
pytest.importorskip('onnx')

import export_onnx  # noqa: E402
from dataset import WindowConfig, make_windows  # noqa: E402  (also puts gimbal_predictor on sys.path)
from layers import pack_context  # noqa: E402
from test_dataset import make_run  # noqa: E402
from train import build_model  # noqa: E402

from gimbal_predictor.context import ContextError, ContextSpec, build_context  # noqa: E402
from gimbal_predictor.history import History  # noqa: E402
from gimbal_predictor.physical_model import rollout  # noqa: E402
from gimbal_predictor.residual_model import ResidualModel, find_model, list_models  # noqa: E402

CFG = WindowConfig(tau_v=0.094, tau_omega=0.12, horizon=8, history=6, cmd_history=4)
SMALL = {'unet': {'base_channels': 8, 'channel_mults': (1, 2), 'blocks_per_level': 1, 'cond_dim': 32,
                  'groups': 4, 'context_hidden': 32},
         'dit': {'hidden': 32, 'depth': 2, 'heads': 2, 'context_hidden': 32},
         'lstm': {'hidden': 16, 'history': CFG.history, 'cmd_history': CFG.cmd_history}}


# ---------------------------------------------------------------- context

def histories(run, R=None):
    n = len(run['imu_t']) + len(run['cmd_t'])
    cmd, odom, imu = History(n), History(n), History(n)
    for t, u in zip(run['cmd_t'], run['u']):
        cmd.add(t, tuple(u))
    for t, v in zip(run['odom_t'], run['odom_v']):
        odom.add(t, v)
    for t, g in zip(run['imu_t'], run['gyro']):
        imu.add(t, g)
    return cmd, odom, imu


def node_contexts(run, w, spec):
    cmd, odom, imu = histories(run)
    return [build_context(t, cmd, odom, imu, spec) for t in w['t']]


def test_context_equals_training():
    run = make_run()
    w = make_windows(run, CFG)
    spec = ContextSpec.from_window(CFG.to_dict())
    assert spec.context_dim == CFG.context_dim
    u_v = torch.cat([torch.as_tensor(w['u_hist']).flatten(1), torch.as_tensor(w['v'])[:, None]], 1)
    ref = pack_context(u_v, torch.as_tensor(w['imu_hist'])).numpy()
    out = node_contexts(run, w, spec)
    assert np.array_equal(np.stack([c for c, _, _ in out]), ref)
    assert np.array_equal([v for _, v, _ in out], w['v'])
    # the rollout from the node's start state is the training rollout
    for n in range(0, len(out), 97):
        _, v0, w0 = out[n]
        u = w['u_hist'][n, -1]
        phys = rollout(v0, w0, u[0], u[1], CFG.tau_v, CFG.tau_omega, CFG.dt, CFG.horizon)[2]
        assert np.array_equal(phys, w['phys'][n])


def test_context_rejects_what_training_drops():
    run = make_run()
    keep = (run['imu_t'] < 1020.0) | (run['imu_t'] > 1020.05)          # 50 ms IMU gap
    for key in ('imu_t', 'imu_t_rec', 'gyro', 'acc'):
        run[key] = run[key][keep]
    spec = ContextSpec.from_window(CFG.to_dict())
    cmd, odom, imu = histories(run)
    w = make_windows(run, CFG)
    accepted = set(np.round(w['t'], 6))
    for t_k in run['cmd_t'][CFG.cmd_history:]:
        try:
            build_context(t_k, cmd, odom, imu, spec)
            node_ok = True
        except ContextError:
            node_ok = False
        if round(t_k, 6) in accepted:
            assert node_ok, t_k
        elif 1020.03 < t_k < 1020.05 + CFG.history * 0.01:
            assert not node_ok, t_k     # gap (1019.99 to 1020.06) right before t_k or in the history


def test_context_errors():
    run = make_run(duration=5.0)
    spec = ContextSpec.from_window(CFG.to_dict())
    cmd, odom, imu = histories(run)
    t_k = run['cmd_t'][100]
    build_context(t_k, cmd, odom, imu, spec)
    with pytest.raises(ContextError, match='commands'):
        build_context(run['cmd_t'][1], cmd, odom, imu, spec)
    # gimbal Pi clock 50 ms behind: at inference (10 ms after t_k) the received IMU samples are
    # stamped up to t_k - 40 ms
    arrived = run['imu_t'] <= t_k + 0.01
    late = {**run, 'imu_t': run['imu_t'][arrived] - 0.05, 'gyro': run['gyro'][arrived]}
    with pytest.raises(ContextError, match='newest IMU A'):
        build_context(t_k, cmd, odom, histories(late)[2], spec)
    with pytest.raises(ContextError, match='odom'):
        stopped = run['odom_t'] < t_k - 0.2                         # /odom stopped 200 ms ago
        build_context(t_k, cmd, histories({**run, 'odom_t': run['odom_t'][stopped]})[1], imu, spec)


def test_history_last_n():
    h = History(5)
    for i in range(8):
        h.add(float(i), (i, -i))
    assert h.last_n_at_or_before(10.0, 6) is None
    t, v = h.last_n_at_or_before(6.5, 3)
    assert np.array_equal(t, [4.0, 5.0, 6.0]) and np.array_equal(v[:, 1], [-4, -5, -6])


# ---------------------------------------------------------------- export

def small_model(kind, objective):
    torch.manual_seed(0)
    model = build_model(kind, CFG.horizon, CFG.context_dim, SMALL[kind], objective)
    with torch.no_grad():
        for p in model.parameters():        # the output layers start at zero
            p.add_(0.1 * torch.randn_like(p))
    ctx = torch.randn(256, CFG.context_dim) * torch.linspace(0.1, 2.0, CFG.context_dim)
    res = 0.3 * torch.randn(256, CFG.horizon, 3)
    model.set_normalization(ctx, res)
    if hasattr(model.net, 'set_output_bounds'):
        model.net.set_output_bounds(0.5 * model._norm_res(res))    # tight, so the projection is active
    return model.eval()


@pytest.fixture
def checkpoint(tmp_path):
    def make(kind, objective):
        model = small_model(kind, objective)
        path = tmp_path / f'{kind}_{objective}.pt'
        torch.save({'state_dict': model.state_dict(), 'model': kind, 'objective': objective,
                    'net_args': SMALL[kind], 'window': CFG.to_dict(), 'R_BA': np.eye(3)[[1, 0, 2]].tolist(),
                    'splits': {'train': ['s1'], 'val': ['s4'], 'test': ['s5']}, 'args': {},
                    'epoch': 1, 'val_loss': 0.5}, path)
        return model, path
    return make


@pytest.mark.parametrize('kind, objective', [('unet', 'flow'), ('unet', 'mse'), ('dit', 'flow'), ('dit', 'mse'),
                                             ('lstm', 'mse')])
def test_exported_model_matches_torch(kind, objective, checkpoint, tmp_path):
    model, path = checkpoint(kind, objective)
    out_dir = tmp_path / 'models'
    assert export_onnx.main([str(path), '--name', 'm', '-N', '3', '--out-dir', str(out_dir)]) == 0
    with pytest.raises(SystemExit, match='exists'):
        export_onnx.main([str(path), '--name', 'm', '--out-dir', str(out_dir)])
    assert list_models(out_dir) == ['m']

    rm = ResidualModel(find_model('m', out_dir), threads=1)
    assert rm.deterministic == (objective == 'mse')
    assert (rm.dt, rm.horizon, rm.spec.context_dim) == (CFG.dt, CFG.horizon, CFG.context_dim)
    assert np.array_equal(rm.R_BA, np.eye(3)[[1, 0, 2]])
    meta = yaml.safe_load(open(out_dir / 'm' / 'model.yaml'))
    assert meta['num_steps'] == (None if rm.deterministic else 3)

    gen = torch.Generator().manual_seed(1)
    context = model.ctx_mean + model.ctx_std * torch.randn(CFG.context_dim, generator=gen)
    noise = torch.randn(16, CFG.horizon, 3, generator=gen)
    out = rm.sample(context.numpy(), None if rm.deterministic else noise.numpy())
    with torch.no_grad():
        ref = model.sample(context[None], 16, 3, noise=noise[None])[0].numpy()
    if rm.deterministic:
        assert out.shape == (1, CFG.horizon, 3)
        ref = ref[:1]
    else:
        assert out.shape == (16, CFG.horizon, 3)
        assert out.std(axis=0).mean() > 1e-3          # the samples differ
    np.testing.assert_allclose(out, ref, atol=1e-4)


def test_find_model_lists_available(tmp_path):
    with pytest.raises(FileNotFoundError, match='available'):
        find_model('nope', tmp_path)
