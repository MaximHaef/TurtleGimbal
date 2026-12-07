"""The model folders shipped in models/ load and give sane output (needs onnxruntime).

The comparison with PyTorch and with the training context is in
tools/flow_predictor/test_export.py.
"""
from pathlib import Path

import numpy as np
import pytest

from gimbal_predictor.residual_model import ResidualModel, find_model, list_models

pytest.importorskip('onnxruntime')

MODELS = Path(__file__).resolve().parents[1] / 'models'


def test_models_present():
    assert list_models(MODELS), f'no model folders in {MODELS}'


@pytest.mark.parametrize('name', list_models(MODELS))
def test_model_runs(name):
    m = ResidualModel(find_model(name, MODELS), threads=1)
    assert m.name == name
    assert m.dt > 0 and m.horizon >= 1 and m.tau_v > 0 and m.tau_omega > 0
    assert np.allclose(m.R_BA @ m.R_BA.T, np.eye(3), atol=1e-6)
    context = np.zeros(m.spec.context_dim)      # standing still, no command
    noise = np.random.default_rng(0).standard_normal((8, m.horizon, 3))
    out = m.sample(context, noise)
    assert out.shape == ((1 if m.deterministic else 8), m.horizon, 3)
    assert np.all(np.isfinite(out))
    assert np.abs(out).max() < 1.0              # rad/s; standing still needs small residuals


def test_bench_models_runs(tmp_path):
    from gimbal_predictor.bench_models import main
    out = tmp_path / 'bench.csv'
    name = list_models(MODELS)[0]
    assert main([name, '--models-dir', str(MODELS), '--threads', '1', '--samples', '2',
                 '--reps', '2', '--warmup', '0', '--csv', str(out)]) == 0
    lines = out.read_text().splitlines()
    assert lines[0].startswith('model,') and len(lines) == 2


def test_mounting_file_replaces_r_ba(tmp_path):
    import yaml
    m = ResidualModel(find_model(list_models(MODELS)[0], MODELS), threads=1)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    (tmp_path / 'ok.yaml').write_text(yaml.safe_dump({'R_BA': R.tolist()}))
    m.use_mounting_file(tmp_path / 'ok.yaml')
    assert np.array_equal(m.R_BA, R) and m.R_BA_source.endswith('ok.yaml')
    (tmp_path / 'bad.yaml').write_text(yaml.safe_dump({'R_BA': (2 * R).tolist()}))
    with pytest.raises(ValueError, match='not a rotation'):
        m.use_mounting_file(tmp_path / 'bad.yaml')
